// =============================================================================
//  cfu.v  --  Fused pixel-wise  Expansion -> Depthwise(3x3|5x5) -> Projection  CFU  (v3)
//             (MobileNetV2 inverted-residual block, INT8, TFLite-exact requant)
//
//  Single-file design: copy this file over proj/<your_proj>/cfu.v
//
//  Architecture (follows Yildirim & Ozturk, "RISC-V Based TinyML Accelerator
//  for Depthwise Separable Convolutions in Edge AI"):
//    * 9 Expansion engines, each an 8-way INT8 MAC tree  (3x3 window in parallel)
//    * 1 Depthwise engine, 9-way MAC
//    * NPE Projection engines (output-stationary accumulators)
//    * 9-bank IFMAP buffer (bank = (row%3)*3 + col%3) -> 3x3 window in 1 cycle
//    * on-the-fly padding (no padded tensor, no F1/F2 feature-map buffer)
//    * fully pipelined: one (channel, 8-input-chunk) is issued per clock
//
//  Deliberate deviation from the paper (a correctness fix):
//    the paper pads the *input* of the expansion with the zero-point.  TFLite
//    pads the *expansion output (F1)* of the depthwise layer, so out-of-bound
//    taps here are masked in the depthwise stage (contribution = 0), which is
//    bit-exact with TFLite/TFLM.
//
//  v3 additions (MobileNetV3 workloads):
//    * depthwise kernel 3x3 OR 5x5, selected per block by cfg[24] (K).  A 5x5 window is read as four 3x3
//      sub-windows (0,0) (0,3) (3,0) (3,3); unused taps carry weight 0; partial sums are accumulated per channel.
//    * three 256-entry int8->int8 activation tables (after the expansion, depthwise and projection requantisers),
//      enabled by cfg[25] bits [0],[1],[2]; exact hard-swish / hard-sigmoid / any elementwise int8 function.
//    * MEMW ids 21/22/23 load those tables (addr = index 0..255 = value+128, data[7:0]); id 4..12 depthwise taps
//      are now addressed {sub_window[1:0], channel>>2}.
//
//  v3.1 additions (squeeze-and-excite):
//    * cfg[26] MODE: 0 normal, 1 SQUEEZE (no projection: every F2 value is added to a per-channel sum RAM),
//      2 EXCITE (F2 is multiplied by a per-channel gate, TFLite int8 MUL arithmetic, before the projection).
//    * cfg[27..33] gate multiplier parameters; MEMW id 24 = gate RAM (one int8 per channel, low byte of a word).
//    * SUMRD (funct7 8): rs1 = channel -> 32-bit sum of F2 over the whole map (valid when the job is idle).
//    * the cfg file grew to 64 registers (CFG index = rs1[5:0]).
//
//  Instruction set  (cfu_op0(funct7, rs1, rs2)):
//    0 PING    -> 0xD5C00001
//    1 CFG     rs1 = cfg register index, rs2 = value
//    2 MEMW    rs1 = {mem_id[4:0], addr[26:0]}, rs2 = 32-bit data
//    3 START
//    4 STATUS  -> {31'b0, busy}
//    5 OUTRD   rs1 = output word index -> 32-bit word (4 int8, NHWC order)
//    6 WAIT    blocks until the accelerator is idle
//    7 CYCLES  -> hardware busy-cycle counter of the last job
// =============================================================================
`timescale 1ns/1ps

// ---------------------------------------------------------------- RAM helpers
module dsc_ram32 #(parameter AW = 8) (
    input              clk,
    input              we,
    input  [AW-1:0]    waddr,
    input  [31:0]      wdata,
    input  [AW-1:0]    raddr,
    output reg [31:0]  rdata
);
    reg [31:0] mem [0:(1<<AW)-1];
    integer i;
    initial begin
        for (i = 0; i < (1<<AW); i = i + 1) mem[i] = 32'd0;
        rdata = 32'd0;
    end
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule

// 64-bit wide read, 32-bit wide write (w32addr = 32-bit word index)
module dsc_ram64 #(parameter AW = 10) (
    input              clk,
    input              we,
    input  [AW:0]      w32addr,
    input  [31:0]      wdata,
    input  [AW-1:0]    raddr,
    output [63:0]      rdata
);
    wire we_lo = we & ~w32addr[0];
    wire we_hi = we &  w32addr[0];
    dsc_ram32 #(AW) lo (.clk(clk), .we(we_lo), .waddr(w32addr[AW:1]), .wdata(wdata),
                        .raddr(raddr), .rdata(rdata[31:0]));
    dsc_ram32 #(AW) hi (.clk(clk), .we(we_hi), .waddr(w32addr[AW:1]), .wdata(wdata),
                        .raddr(raddr), .rdata(rdata[63:32]));
endmodule

// ------------------------------------------------- TFLite-exact requantiser
//  q = clamp( MultiplyByQuantizedMultiplier(acc+bias, mult, shift) + zp )
//  Latency: v_out appears 6 cycles after v_in (inputs sampled in the v_in cycle)
module dsc_requant (
    input                     clk,
    input                     v_in,
    input  signed [31:0]      acc,
    input  signed [31:0]      bias,
    input  signed [31:0]      mult,
    input  signed [31:0]      shift,
    input  signed [31:0]      zp,
    input  signed [31:0]      amin,
    input  signed [31:0]      amax,
    output reg                v_out,
    output reg signed [7:0]   q_out
);
    reg v0, v1, v2, v3, v4;
    // stage 0 : bias add
    reg signed [31:0] x0, m0;  reg signed [31:0] s0;
    // stage 1 : left shift
    reg signed [31:0] x1, m1;  reg [4:0] r1;
    // stage 2/3 : 32x32 multiply (two registers so Vivado can use DSP pipeline regs)
    reg signed [63:0] p2, p3;  reg [4:0] r2, r3; reg o2, o3;
    // stage 4 : saturating rounding doubling high mul
    reg signed [31:0] h4;      reg [4:0] r4;

    wire [4:0] lsh = (s0 > 0) ? s0[4:0] : 5'd0;
    wire signed [31:0] negs = -s0;
    wire [4:0] rsh = (s0 > 0) ? 5'd0 : negs[4:0];

    // stage 4 helpers
    wire signed [63:0] nudge = p3[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824;
    wire signed [63:0] t4    = p3 + nudge;
    wire signed [63:0] t4n   = t4 + 64'sd2147483647;      // trunc-toward-zero for negatives
    wire signed [63:0] q4    = t4[63] ? (t4n >>> 31) : (t4 >>> 31);

    // stage 5 helpers
    wire [31:0] mask  = (32'd1 << r4) - 32'd1;
    wire [31:0] rem   = h4 & mask;
    wire [31:0] thr   = (mask >> 1) + (h4[31] ? 32'd1 : 32'd0);
    wire signed [31:0] sh5 = h4 >>> r4;
    wire signed [31:0] rd5 = sh5 + ((rem > thr) ? 32'sd1 : 32'sd0);
    wire signed [31:0] zz  = rd5 + zp;
    wire signed [31:0] cl  = (zz < amin) ? amin : ((zz > amax) ? amax : zz);

    initial begin v0=0; v1=0; v2=0; v3=0; v4=0; v_out=0; q_out=0; end

    always @(posedge clk) begin
        // 0
        v0 <= v_in;  x0 <= acc + bias;  m0 <= mult;  s0 <= shift;
        // 1
        v1 <= v0;    x1 <= x0 << lsh;   m1 <= m0;    r1 <= rsh;
        // 2
        v2 <= v1;    p2 <= x1 * m1;     r2 <= r1;
        o2 <= (x1 == 32'sh80000000) && (m1 == 32'sh80000000);
        // 3
        v3 <= v2;    p3 <= p2;          r3 <= r2;    o3 <= o2;
        // 4
        v4 <= v3;    h4 <= o3 ? 32'sh7fffffff : q4[31:0];  r4 <= r3;
        // 5
        v_out <= v4; q_out <= cl[7:0];
    end
endmodule


// 256-entry int8 -> int8 activation table (distributed RAM, asynchronous read)
module dsc_lut8 (
    input              clk,
    input              we,
    input  [7:0]       waddr,
    input  [7:0]       wdata,
    input  [7:0]       idx,       // = value + 128  (i.e. value with its MSB flipped)
    output [7:0]       q
);
    reg [7:0] mem [0:255];
    integer i;
    initial for (i = 0; i < 256; i = i + 1) mem[i] = i[7:0] ^ 8'h80;     // identity
    always @(posedge clk) if (we) mem[waddr] <= wdata;
    assign q = mem[idx];
endmodule

// ============================================================ accelerator core
module dsc_core #(
    parameter NPE     = 56,   // projection engines (max output channels P per pass)
    parameter MAXM_AW = 10,   // expanded-channel index width  (M <= 1024)
    parameter PAW     = 7,    // output-channel index width    (P <= 128)
    parameter IF_AW   = 10,   // IFMAP bank depth (64-bit words)
    parameter EXW_AW  = 13,   // expansion-weight depth (64-bit words): M*N <= 8*2^EXW_AW
    parameter OUT_AW  = 12    // output buffer depth (32-bit words)
)(
    input                  clk,
    input                  reset,
    input  [2047:0]        cfg_bus,
    input                  start,
    output reg             busy,
    output reg [31:0]      cycle_cnt,
    input                  mw_en,
    input  [4:0]           mw_id,
    input  [26:0]          mw_addr,
    input  [31:0]          mw_data,
    input  [OUT_AW-1:0]    out_rd_addr,
    output [31:0]          out_rd_data,
    input  [9:0]           sum_rd_addr,
    output [31:0]          sum_rd_data
);
    // ------------------------------------------------------------- config regs
    wire [31:0] c_H      = cfg_bus[ 0*32 +: 32];
    wire [31:0] c_W      = cfg_bus[ 1*32 +: 32];
    wire [31:0] c_M      = cfg_bus[ 3*32 +: 32];
    wire [31:0] c_P      = cfg_bus[ 4*32 +: 32];
    wire [31:0] c_STRIDE = cfg_bus[ 5*32 +: 32];
    wire [31:0] c_OUT_H  = cfg_bus[ 6*32 +: 32];
    wire [31:0] c_OUT_W  = cfg_bus[ 7*32 +: 32];
    wire [31:0] c_ROWOFF = cfg_bus[ 8*32 +: 32];
    wire [31:0] c_COLOFF = cfg_bus[ 9*32 +: 32];
    wire [31:0] c_EXINOFF= cfg_bus[10*32 +: 32];
    wire [31:0] c_EXZP   = cfg_bus[11*32 +: 32];
    wire [31:0] c_EXMIN  = cfg_bus[12*32 +: 32];
    wire [31:0] c_EXMAX  = cfg_bus[13*32 +: 32];
    wire [31:0] c_DWINOFF= cfg_bus[14*32 +: 32];
    wire [31:0] c_DWZP   = cfg_bus[15*32 +: 32];
    wire [31:0] c_DWMIN  = cfg_bus[16*32 +: 32];
    wire [31:0] c_DWMAX  = cfg_bus[17*32 +: 32];
    wire [31:0] c_PRINOFF= cfg_bus[18*32 +: 32];
    wire [31:0] c_PRZP   = cfg_bus[19*32 +: 32];
    wire [31:0] c_PRMIN  = cfg_bus[20*32 +: 32];
    wire [31:0] c_PRMAX  = cfg_bus[21*32 +: 32];
    wire [31:0] c_WQN    = cfg_bus[22*32 +: 32];   // ceil(W/3) * (N/8)
    wire [31:0] c_NC     = cfg_bus[23*32 +: 32];   // N/8
    wire [31:0] c_K      = cfg_bus[24*32 +: 32];   // depthwise kernel: 5 -> 5x5, anything else -> 3x3
    wire [31:0] c_LUTEN  = cfg_bus[25*32 +: 32];   // [0] expansion LUT, [1] depthwise LUT, [2] projection LUT
    wire [31:0] c_MODE   = cfg_bus[26*32 +: 32];   // 0 normal, 1 squeeze, 2 excite
    wire [31:0] c_GIN1OFF= cfg_bus[27*32 +: 32];   // gate multiply: -zero_point of the feature map (input 1)
    wire [31:0] c_GIN2OFF= cfg_bus[28*32 +: 32];   //                -zero_point of the gate (input 2)
    wire [31:0] c_GOUTZP = cfg_bus[29*32 +: 32];
    wire [31:0] c_GMULT  = cfg_bus[30*32 +: 32];
    wire [31:0] c_GSHIFT = cfg_bus[31*32 +: 32];
    wire [31:0] c_GMIN   = cfg_bus[32*32 +: 32];
    wire [31:0] c_GMAX   = cfg_bus[33*32 +: 32];
    wire squeeze = (c_MODE[1:0] == 2'd1);
    wire excite  = (c_MODE[1:0] == 2'd2);

    wire       k5     = (c_K[3:0] == 4'd5);
    wire [1:0] s_last = k5 ? 2'd3 : 2'd0;           // sub-windows per output pixel: 4 (5x5) or 1 (3x3)

    // ---------------------------------------------------------- tag pipeline
    localparam TW  = 32;  // [9:0] m [10] first_m [11] last_m [12] first_c [13] last_c [22:14] vmask
                          // [24:23] rm [26:25] cm [28:27] s [29] first_s [30] last_s [31] first_pixel
    localparam TPN = 31;  // tag stages X0 .. X30
    reg  [TW-1:0] tp  [0:TPN-1];
    reg           tvp [0:TPN-1];
    integer ti;
    initial for (ti = 0; ti < TPN; ti = ti + 1) begin tp[ti] = 0; tvp[ti] = 0; end

    // -------------------------------------------------------- issue-side state
    localparam S_IDLE=3'd0, S_INIT1=3'd1, S_INIT2=3'd2, S_PREP0=3'd3,
               S_PREP1=3'd4, S_ISSUE=3'd5, S_GAP=3'd6, S_DRAIN=3'd7;
    reg [2:0]  state;
    reg [9:0]  oy, ox;
    reg signed [11:0] r0, c0;
    reg [9:0]  m_cnt;
    reg [4:0]  chunk;
    reg [1:0]  pre_s, is_cnt;
    reg [EXW_AW-1:0] exw_base, exw_addr;
    reg [15:0] mnc, gap_len, gap_cnt;
    reg [19:0] pix_total;
    reg [31:0] out_total;
    reg [7:0]  drain_cnt;

    // output-side state (declared early: used by the FSM drain condition)
    reg [1:0]  byte_idx;
    reg [7:0]  ob0, ob1, ob2;
    reg        out_we;
    reg [OUT_AW-1:0] out_waddr;
    reg [31:0] out_wdata;
    reg [31:0] out_wcnt;

    // window parameters: PREP computes them for every sub-window of the pixel
    reg [2:0]  rv_r, cv_r;
    reg [1:0]  rm_r, cm_r;
    reg [6:0]  qr0, qr1, qr2, qc0, qc1, qc2;
    reg [IF_AW-1:0] base_r [0:35];                  // [sub_window*9 + bank]
    reg [8:0]  vmask_s [0:3];
    reg [1:0]  rm_s [0:3];
    reg [1:0]  cm_s [0:3];
    reg [IF_AW-1:0] ifm_addr [0:8];

    initial begin
        state = S_IDLE; busy = 0; cycle_cnt = 0; gap_cnt = 0;
        byte_idx = 0; out_we = 0; out_wcnt = 0;
    end

    // integer divide-by-3 for 0..1023 (verified exhaustively in scripts/)
    function [9:0] div3; input [9:0] x; reg [19:0] t; begin
        t = x * 10'd683; div3 = t[19:11]; end endfunction

    wire signed [12:0] Hs = {1'b0, c_H[11:0]};
    wire signed [12:0] Ws = {1'b0, c_W[11:0]};

    // PREP0: origin of sub-window pre_s  (rows +3 for pre_s[1], cols +3 for pre_s[0])
    wire signed [11:0] r0s  = r0 + (pre_s[1] ? 12'sd3 : 12'sd0);
    wire signed [11:0] c0s  = c0 + (pre_s[0] ? 12'sd3 : 12'sd0);
    wire signed [11:0] r0p1 = r0s + 12'sd1, r0p2 = r0s + 12'sd2;
    wire signed [11:0] c0p1 = c0s + 12'sd1, c0p2 = c0s + 12'sd2;
    wire [9:0] xr0 = r0s  + 12'sd258, xr1 = r0p1 + 12'sd258, xr2 = r0p2 + 12'sd258;
    wire [9:0] xc0 = c0s  + 12'sd258, xc1 = c0p1 + 12'sd258, xc2 = c0p2 + 12'sd258;
    wire [9:0] dr0 = div3(xr0), dr1 = div3(xr1), dr2 = div3(xr2);
    wire [9:0] dc0 = div3(xc0), dc1 = div3(xc1), dc2 = div3(xc2);

    // PREP1 combinational helpers
    wire [IF_AW-1:0] Rt0 = rv_r[0] ? qr0 * c_WQN[IF_AW-1:0] : {IF_AW{1'b0}};
    wire [IF_AW-1:0] Rt1 = rv_r[1] ? qr1 * c_WQN[IF_AW-1:0] : {IF_AW{1'b0}};
    wire [IF_AW-1:0] Rt2 = rv_r[2] ? qr2 * c_WQN[IF_AW-1:0] : {IF_AW{1'b0}};
    wire [IF_AW-1:0] Ct0 = cv_r[0] ? qc0 * c_NC[IF_AW-1:0]  : {IF_AW{1'b0}};
    wire [IF_AW-1:0] Ct1 = cv_r[1] ? qc1 * c_NC[IF_AW-1:0]  : {IF_AW{1'b0}};
    wire [IF_AW-1:0] Ct2 = cv_r[2] ? qc2 * c_NC[IF_AW-1:0]  : {IF_AW{1'b0}};
    wire [3*IF_AW-1:0] Rt = {Rt2, Rt1, Rt0};
    wire [3*IF_AW-1:0] Ct = {Ct2, Ct1, Ct0};

    wire last_pix  = (ox == c_OUT_W[9:0] - 10'd1) && (oy == c_OUT_H[9:0] - 10'd1);
    wire start_acc = start && (state == S_IDLE);

    integer b;
    reg [1:0] dy, dx;
    reg [8:0] vm_tmp;

    always @(posedge clk) begin
        if (reset) begin
            state <= S_IDLE; busy <= 1'b0;
        end else begin
            if (busy) cycle_cnt <= cycle_cnt + 32'd1;
            case (state)
            S_IDLE: if (start) begin
                busy <= 1'b1; cycle_cnt <= 32'd0;
                oy <= 0; ox <= 0;
                r0 <= c_ROWOFF[11:0]; c0 <= c_COLOFF[11:0];
                m_cnt <= 0; chunk <= 0; exw_base <= 0; pre_s <= 0; is_cnt <= 0; drain_cnt <= 0;
                state <= S_INIT1;
            end
            S_INIT1: begin
                mnc       <= k5 ? ((c_M[15:0] * c_NC[15:0]) << 2) : (c_M[15:0] * c_NC[15:0]);
                pix_total <= c_OUT_H[9:0] * c_OUT_W[9:0];
                state <= S_INIT2;
            end
            S_INIT2: begin
                out_total <= pix_total * c_P[7:2];
                gap_len   <= squeeze ? 16'd0 : (((c_P[15:0] + 16'd4) > mnc) ? (c_P[15:0] + 16'd4 - mnc) : 16'd0);
                state <= S_PREP0;
            end
            S_PREP0: begin
                rv_r[0] <= (r0s  >= 0) && ($signed({r0s[11],  r0s})  < Hs);
                rv_r[1] <= (r0p1 >= 0) && ($signed({r0p1[11], r0p1}) < Hs);
                rv_r[2] <= (r0p2 >= 0) && ($signed({r0p2[11], r0p2}) < Hs);
                cv_r[0] <= (c0s  >= 0) && ($signed({c0s[11],  c0s})  < Ws);
                cv_r[1] <= (c0p1 >= 0) && ($signed({c0p1[11], c0p1}) < Ws);
                cv_r[2] <= (c0p2 >= 0) && ($signed({c0p2[11], c0p2}) < Ws);
                rm_r <= xr0 - 3*dr0;
                cm_r <= xc0 - 3*dc0;
                qr0 <= dr0 - 10'd86; qr1 <= dr1 - 10'd86; qr2 <= dr2 - 10'd86;
                qc0 <= dc0 - 10'd86; qc1 <= dc1 - 10'd86; qc2 <= dc2 - 10'd86;
                state <= S_PREP1;
            end
            S_PREP1: begin
                for (b = 0; b < 9; b = b + 1) begin
                    dy = (b/3 + 3 - rm_r) % 3;
                    dx = (b%3 + 3 - cm_r) % 3;
                    base_r[pre_s*9 + b] <= Rt[dy*IF_AW +: IF_AW] + Ct[dx*IF_AW +: IF_AW];
                    vm_tmp[b] = rv_r[dy] & cv_r[dx];
                end
                vmask_s[pre_s] <= vm_tmp;
                rm_s[pre_s]    <= rm_r;
                cm_s[pre_s]    <= cm_r;
                if (pre_s == s_last) begin
                    is_cnt <= 0; state <= S_ISSUE;
                end else begin
                    pre_s <= pre_s + 2'd1; state <= S_PREP0;
                end
            end
            S_ISSUE: begin
                if (chunk == c_NC[4:0] - 5'd1) begin
                    chunk <= 0;
                    if (is_cnt == s_last) begin
                        is_cnt <= 0;
                        exw_base <= exw_base + c_NC[EXW_AW-1:0];
                        if (m_cnt == c_M[9:0] - 10'd1) begin
                            m_cnt <= 0; exw_base <= 0; pre_s <= 0;
                            if (last_pix) state <= S_DRAIN;
                            else begin
                                if (ox == c_OUT_W[9:0] - 10'd1) begin
                                    ox <= 0; oy <= oy + 10'd1;
                                    r0 <= r0 + c_STRIDE[11:0]; c0 <= c_COLOFF[11:0];
                                end else begin
                                    ox <= ox + 10'd1; c0 <= c0 + c_STRIDE[11:0];
                                end
                                gap_cnt <= gap_len;
                                state <= (gap_len != 0) ? S_GAP : S_PREP0;
                            end
                        end else m_cnt <= m_cnt + 10'd1;
                    end else is_cnt <= is_cnt + 2'd1;
                end else chunk <= chunk + 5'd1;
            end
            S_GAP: begin
                gap_cnt <= gap_cnt - 16'd1;
                if (gap_cnt == 16'd1) state <= S_PREP0;
            end
            S_DRAIN: begin
                drain_cnt <= drain_cnt + 8'd1;
                if (squeeze ? (drain_cnt == 8'd60) : ((out_wcnt == out_total) && !out_we)) begin
                    busy <= 1'b0; state <= S_IDLE;
                end
            end
            default: state <= S_IDLE;
            endcase
        end
    end

    // --------------------------------------------- issue datapath registers
    wire [TW-1:0] tag_next = {((oy == 10'd0) && (ox == 10'd0)), (is_cnt == s_last), (is_cnt == 2'd0), is_cnt, cm_s[is_cnt], rm_s[is_cnt],
                              vmask_s[is_cnt], (chunk == c_NC[4:0]-5'd1), (chunk == 5'd0),
                              (m_cnt == c_M[9:0]-10'd1), (m_cnt == 10'd0), m_cnt};
    integer bq;
    always @(posedge clk) begin
        tp[0]  <= tag_next;
        tvp[0] <= (state == S_ISSUE) && !reset;
        for (ti = 1; ti < TPN; ti = ti + 1) begin tp[ti] <= tp[ti-1]; tvp[ti] <= tvp[ti-1]; end
        for (bq = 0; bq < 9; bq = bq + 1) ifm_addr[bq] <= base_r[is_cnt*9 + bq] + chunk;
        exw_addr <= exw_base + chunk;
    end

    // ----------------------------------------------------------- memory decode
    wire [9*64-1:0] ifm_rd;
    wire [63:0]     exw_rd;
    wire [31:0] exb_rd, exm_rd, exs_rd;
    wire [31:0] dwb_rd, dwm_rd, dws_rd;
    wire [31:0] prb_rd, prm_rd, prs_rd;
    wire [9*32-1:0] dww_rd;
    wire [NPE*32-1:0] prw_rd;

    wire [9:0] m3  = tp[3][9:0];
    wire [9:0] m13 = tp[13][9:0];
    wire [9:0] m28 = tp[28][9:0];
    wire [MAXM_AW-1:0] dww_raddr = {tp[10][28:27], tp[10][9:2]};     // {sub_window, channel>>2}
    reg  [PAW-1:0] post_p;

    dsc_ram64 #(EXW_AW) u_exw (.clk(clk), .we(mw_en && mw_id == 5'd0), .w32addr(mw_addr[EXW_AW:0]),
                               .wdata(mw_data), .raddr(exw_addr), .rdata(exw_rd));
    dsc_ram32 #(MAXM_AW) u_exb (.clk(clk), .we(mw_en && mw_id==5'd1), .waddr(mw_addr[MAXM_AW-1:0]), .wdata(mw_data), .raddr(m3), .rdata(exb_rd));
    dsc_ram32 #(MAXM_AW) u_exm (.clk(clk), .we(mw_en && mw_id==5'd2), .waddr(mw_addr[MAXM_AW-1:0]), .wdata(mw_data), .raddr(m3), .rdata(exm_rd));
    dsc_ram32 #(MAXM_AW) u_exs (.clk(clk), .we(mw_en && mw_id==5'd3), .waddr(mw_addr[MAXM_AW-1:0]), .wdata(mw_data), .raddr(m3), .rdata(exs_rd));
    dsc_ram32 #(MAXM_AW) u_dwb (.clk(clk), .we(mw_en && mw_id==5'd13), .waddr(mw_addr[MAXM_AW-1:0]), .wdata(mw_data), .raddr(m13), .rdata(dwb_rd));
    dsc_ram32 #(MAXM_AW) u_dwm (.clk(clk), .we(mw_en && mw_id==5'd14), .waddr(mw_addr[MAXM_AW-1:0]), .wdata(mw_data), .raddr(m13), .rdata(dwm_rd));
    dsc_ram32 #(MAXM_AW) u_dws (.clk(clk), .we(mw_en && mw_id==5'd15), .waddr(mw_addr[MAXM_AW-1:0]), .wdata(mw_data), .raddr(m13), .rdata(dws_rd));
    dsc_ram32 #(PAW) u_prb (.clk(clk), .we(mw_en && mw_id==5'd17), .waddr(mw_addr[PAW-1:0]), .wdata(mw_data), .raddr(post_p), .rdata(prb_rd));
    dsc_ram32 #(PAW) u_prm (.clk(clk), .we(mw_en && mw_id==5'd18), .waddr(mw_addr[PAW-1:0]), .wdata(mw_data), .raddr(post_p), .rdata(prm_rd));
    dsc_ram32 #(PAW) u_prs (.clk(clk), .we(mw_en && mw_id==5'd19), .waddr(mw_addr[PAW-1:0]), .wdata(mw_data), .raddr(post_p), .rdata(prs_rd));

    genvar g;
    generate
        for (g = 0; g < 9; g = g + 1) begin : G_BANK
            dsc_ram64 #(IF_AW) u_if (.clk(clk), .we(mw_en && mw_id == 5'd20 && mw_addr[26:23] == g),
                                     .w32addr(mw_addr[IF_AW:0]), .wdata(mw_data),
                                     .raddr(ifm_addr[g]), .rdata(ifm_rd[g*64 +: 64]));
            // depthwise filter bank for tap g of every sub-window: address {sub_window, channel>>2}
            dsc_ram32 #(MAXM_AW) u_dw (.clk(clk), .we(mw_en && mw_id == (5'd4 + g)),
                                     .waddr(mw_addr[MAXM_AW-1:0]), .wdata(mw_data),
                                     .raddr(dww_raddr), .rdata(dww_rd[g*32 +: 32]));
        end
        for (g = 0; g < NPE; g = g + 1) begin : G_PRW
            dsc_ram32 #(8) u_pw (.clk(clk), .we(mw_en && mw_id == 5'd16 && mw_addr[15:8] == g),
                                 .waddr(mw_addr[7:0]), .wdata(mw_data),
                                 .raddr(m28[9:2]), .rdata(prw_rd[g*32 +: 32]));
        end
    endgenerate

    // =================================================== Expansion (9 engines)
    reg ev4;
    initial ev4 = 0;
    always @(posedge clk) ev4 <= tvp[3] && tp[3][13];

    wire [9*8-1:0] f1q_flat;
    wire [8:0]     f1v_w;

    generate
        for (g = 0; g < 9; g = g + 1) begin : ENG
            reg signed [17:0] prod [0:7];
            reg signed [20:0] sum8;
            reg signed [31:0] acc;
            wire [63:0] d = ifm_rd[g*64 +: 64];
            integer i;
            initial acc = 0;
            always @(posedge clk) begin
                for (i = 0; i < 8; i = i + 1)
                    prod[i] <= ($signed(d[i*8 +: 8]) + $signed(c_EXINOFF[9:0])) * $signed(exw_rd[i*8 +: 8]);
                sum8 <= prod[0] + prod[1] + prod[2] + prod[3] + prod[4] + prod[5] + prod[6] + prod[7];
                if (tvp[3]) acc <= (tp[3][12] ? 32'sd0 : acc) + sum8;
            end
            wire signed [7:0] qo;
            dsc_requant u_rq (.clk(clk), .v_in(ev4), .acc(acc), .bias(exb_rd), .mult(exm_rd),
                              .shift(exs_rd), .zp(c_EXZP), .amin(c_EXMIN), .amax(c_EXMAX),
                              .v_out(f1v_w[g]), .q_out(qo));
            assign f1q_flat[g*8 +: 8] = qo;
        end
    endgenerate

    // ---- expansion activation table (hard-swish etc.), registered: F1 valid in X11
    reg [9*8-1:0] f1a_flat;
    wire [9*8-1:0] f1lut_flat;
    generate
        for (g = 0; g < 9; g = g + 1) begin : L1
            dsc_lut8 u_l (.clk(clk), .we(mw_en && mw_id == 5'd21), .waddr(mw_addr[7:0]), .wdata(mw_data[7:0]),
                          .idx({~f1q_flat[g*8+7], f1q_flat[g*8 +: 7]}), .q(f1lut_flat[g*8 +: 8]));
        end
    endgenerate
    reg dv11, dv12, dv13, dv14;
    initial begin dv11 = 0; dv12 = 0; dv13 = 0; dv14 = 0; end
    always @(posedge clk) begin
        f1a_flat <= c_LUTEN[0] ? f1lut_flat : f1q_flat;
        dv11 <= f1v_w[0];
    end

    // ====================================================== Depthwise engine
    function [3:0] tapidx; input integer bb; input [1:0] rm; input [1:0] cm;
        integer ddy, ddx;
        begin ddy = (bb/3 + 3 - rm) % 3; ddx = (bb%3 + 3 - cm) % 3; tapidx = ddy*3 + ddx; end
    endfunction

    wire [8:0] vm11 = tp[11][22:14];
    wire [1:0] rm11 = tp[11][24:23];
    wire [1:0] cm11 = tp[11][26:25];
    wire [1:0] bs11 = tp[11][1:0];

    reg signed [17:0] dprod [0:8];
    reg signed [31:0] dsum, dacc;
    reg [31:0] wsel; reg [7:0] wbyte; reg signed [9:0] tval;
    reg [3:0]  tapk;
    integer k;
    // Balanced adder tree, 22 bits (9 x 18-bit signed products need 18+4=22). Same value and same
    // latency as the old 9-term chain, but 4 adder levels instead of 8 chained ones (timing fix).
    wire signed [21:0] dp_s01 = dprod[0] + dprod[1];
    wire signed [21:0] dp_s23 = dprod[2] + dprod[3];
    wire signed [21:0] dp_s45 = dprod[4] + dprod[5];
    wire signed [21:0] dp_s67 = dprod[6] + dprod[7];
    wire signed [21:0] dp_a   = dp_s01 + dp_s23;
    wire signed [21:0] dp_b   = dp_s45 + dp_s67;
    wire signed [21:0] dp_ab  = dp_a + dp_b;
    wire signed [21:0] dsum_w = dp_ab + dprod[8];
    always @(posedge clk) begin
        for (k = 0; k < 9; k = k + 1) begin             // X11: nine products (one sub-window)
            tapk  = tapidx(k, rm11, cm11);
            wsel  = dww_rd[tapk*32 +: 32];
            wbyte = wsel[bs11*8 +: 8];
            tval  = vm11[k] ? ($signed(f1a_flat[k*8 +: 8]) + $signed(c_DWINOFF[9:0])) : 10'sd0;
            dprod[k] <= tval * $signed(wbyte);
        end
        dsum <= dsum_w;                                                     // X12 -> X13
        dv12 <= dv11;
        dv13 <= dv12;
        if (dv13) dacc <= (tp[13][29] ? 32'sd0 : dacc) + dsum;             // X13 -> X14: sum the sub-windows
        dv14 <= dv13 && tp[13][30];                                          // complete only after the last one
    end

    wire dqv; wire signed [7:0] dq;
    dsc_requant u_rq_dw (.clk(clk), .v_in(dv14), .acc(dacc), .bias(dwb_rd), .mult(dwm_rd),
                         .shift(dws_rd), .zp(c_DWZP), .amin(c_DWMIN), .amax(c_DWMAX),
                         .v_out(dqv), .q_out(dq));                           // output valid in X20

    // ---- depthwise activation table, registered: F2 valid in X21
    wire [7:0] f2lut;
    dsc_lut8 u_l2 (.clk(clk), .we(mw_en && mw_id == 5'd22), .waddr(mw_addr[7:0]), .wdata(mw_data[7:0]),
                   .idx({~dq[7], dq[6:0]}), .q(f2lut));
    reg signed [7:0] f2a;
    reg f2v21;
    initial f2v21 = 0;
    always @(posedge clk) begin
        f2a   <= c_LUTEN[1] ? f2lut : dq;
        f2v21 <= dqv;
    end

    // ============================================ squeeze-and-excite support
    // gate RAM: one int8 per expanded channel (low byte of a word); read at X20 -> valid X21 together with F2
    wire [31:0] gate_rd;
    dsc_ram32 #(MAXM_AW) u_gate (.clk(clk), .we(mw_en && mw_id == 5'd24), .waddr(mw_addr[MAXM_AW-1:0]),
                                 .wdata(mw_data), .raddr(tp[20][9:0]), .rdata(gate_rd));
    // gating multiply = TFLite int8 MUL:  clamp(out_zp + mbqm((a-za)*(b-zb), mult, shift))   (X21 -> product X22 -> 6 clocks)
    reg signed [19:0] gprod;
    reg gv22;
    initial gv22 = 0;
    always @(posedge clk) begin
        gprod <= ($signed(f2a) + $signed(c_GIN1OFF[9:0])) * ($signed(gate_rd[7:0]) + $signed(c_GIN2OFF[9:0]));
        gv22  <= f2v21;
    end
    wire signed [31:0] gprod32 = gprod;
    wire gqv; wire signed [7:0] gq;
    dsc_requant u_rq_g (.clk(clk), .v_in(gv22), .acc(gprod32), .bias(32'sd0), .mult(c_GMULT), .shift(c_GSHIFT),
                        .zp(c_GOUTZP), .amin(c_GMIN), .amax(c_GMAX), .v_out(gqv), .q_out(gq));   // output valid X28
    // bypass path (F2 delayed to X28), then select: excite -> gated value, otherwise F2 unchanged
    reg signed [7:0] f2d [1:7];
    reg [7:1] fvd;
    integer fi;
    initial fvd = 0;
    always @(posedge clk) begin
        f2d[1] <= f2a; fvd[1] <= f2v21;
        for (fi = 2; fi <= 7; fi = fi + 1) begin f2d[fi] <= f2d[fi-1]; fvd[fi] <= fvd[fi-1]; end
    end
    reg signed [7:0] f2g;
    reg f2gv;
    initial f2gv = 0;
    always @(posedge clk) begin
        f2g  <= excite ? gq : f2d[7];
        f2gv <= excite ? gqv : fvd[7];                                       // valid X29
    end

    // squeeze: per-channel sum of F2 over all output pixels (read-modify-write, 2 clocks; a channel recurs once per pixel)
    reg signed [31:0] sumram [0:1023];
    integer si;
    initial for (si = 0; si < 1024; si = si + 1) sumram[si] = 0;
    wire [9:0] sum_raddr = busy ? tp[21][9:0] : sum_rd_addr;
    reg signed [31:0] sum_rd;
    reg signed [7:0] sq_val;
    reg sq_first, sq_v;
    reg [9:0] sq_m;
    initial sq_v = 0;
    always @(posedge clk) begin
        sum_rd   <= sumram[sum_raddr];
        sq_val   <= f2a;
        sq_first <= tp[21][31];
        sq_m     <= tp[21][9:0];
        sq_v     <= squeeze && f2v21;
        if (sq_v) sumram[sq_m] <= (sq_first ? 32'sd0 : sum_rd) + {{24{sq_val[7]}}, sq_val};
    end
    assign sum_rd_data = sum_rd;

    // ================================================ Projection (NPE engines)
    wire [1:0] bs29 = tp[29][1:0];
    wire signed [9:0] f2off = $signed(f2g) + $signed(c_PRINOFF[9:0]);
    reg pv30;
    initial pv30 = 0;
    always @(posedge clk) pv30 <= f2gv && !squeeze;

    wire load_snap = pv30 && tp[30][11];
    wire [NPE*32-1:0] newsum_flat;
    reg  [NPE*32-1:0] snap_flat;
    reg  post_v0, post_active;

    generate
        for (g = 0; g < NPE; g = g + 1) begin : PE
            reg signed [17:0] pprod;
            reg signed [31:0] pacc;
            wire [31:0] wword = prw_rd[g*32 +: 32];
            wire [7:0]  wb    = wword[bs29*8 +: 8];
            initial begin pacc = 0; pprod = 0; end
            always @(posedge clk) begin
                pprod <= f2off * $signed(wb);
                if (pv30) pacc <= (tp[30][10] ? 32'sd0 : pacc) + pprod;
            end
            assign newsum_flat[g*32 +: 32] = (tp[30][10] ? 32'sd0 : pacc) + pprod;
        end
    endgenerate

    initial begin post_v0 = 0; post_active = 0; post_p = 0; end
    always @(posedge clk) begin
        post_v0 <= 1'b0;
        if (load_snap) begin
            snap_flat   <= newsum_flat;
            post_active <= 1'b1;
            post_p      <= 0;
        end else begin
            if (post_active) begin
                post_v0 <= 1'b1;
                if (post_p == c_P[PAW-1:0] - 1'b1) post_active <= 1'b0;
                else post_p <= post_p + 1'b1;
            end
            if (post_v0) snap_flat <= {32'd0, snap_flat[NPE*32-1:32]};
        end
    end

    wire pqv; wire signed [7:0] pq;
    dsc_requant u_rq_pr (.clk(clk), .v_in(post_v0), .acc(snap_flat[31:0]), .bias(prb_rd), .mult(prm_rd),
                         .shift(prs_rd), .zp(c_PRZP), .amin(c_PRMIN), .amax(c_PRMAX),
                         .v_out(pqv), .q_out(pq));

    // ---- projection output activation table
    wire [7:0] oplut;
    dsc_lut8 u_l3 (.clk(clk), .we(mw_en && mw_id == 5'd23), .waddr(mw_addr[7:0]), .wdata(mw_data[7:0]),
                   .idx({~pq[7], pq[6:0]}), .q(oplut));
    reg signed [7:0] pqa;
    reg pqva;
    initial pqva = 0;
    always @(posedge clk) begin
        pqa  <= c_LUTEN[2] ? oplut : pq;
        pqva <= pqv;
    end

    // ------------------------------------------ pack int8 -> 32-bit output words
    always @(posedge clk) begin
        out_we <= 1'b0;
        if (start_acc) begin
            out_wcnt <= 32'd0; byte_idx <= 2'd0;
        end else if (pqva) begin
            byte_idx <= byte_idx + 2'd1;
            case (byte_idx)
                2'd0: ob0 <= pqa;
                2'd1: ob1 <= pqa;
                2'd2: ob2 <= pqa;
                2'd3: begin
                    out_we    <= 1'b1;
                    out_wdata <= {pqa, ob2, ob1, ob0};
                    out_waddr <= out_wcnt[OUT_AW-1:0];
                    out_wcnt  <= out_wcnt + 32'd1;
                end
            endcase
        end
    end

    dsc_ram32 #(OUT_AW) u_out (.clk(clk), .we(out_we), .waddr(out_waddr), .wdata(out_wdata),
                               .raddr(out_rd_addr), .rdata(out_rd_data));
endmodule

// ================================================================== CFU top
module Cfu (
    input               cmd_valid,
    output              cmd_ready,
    input      [9:0]    cmd_payload_function_id,
    input      [31:0]   cmd_payload_inputs_0,
    input      [31:0]   cmd_payload_inputs_1,
    output              rsp_valid,
    input               rsp_ready,
    output     [31:0]   rsp_payload_outputs_0,
    input               reset,
    input               clk
);
    localparam F_PING=7'd0, F_CFG=7'd1, F_MEMW=7'd2, F_START=7'd3,
               F_STATUS=7'd4, F_OUTRD=7'd5, F_WAIT=7'd6, F_CYCLES=7'd7, F_SUMRD=7'd8;
    localparam ST_IDLE=3'd0, ST_RD1=3'd1, ST_RD2=3'd2, ST_WAIT=3'd3, ST_RSP=3'd4;
    localparam OUT_AW = 12;

    reg [31:0] cfg [0:63];
    wire [2047:0] cfg_bus;
    genvar gi;
    generate for (gi = 0; gi < 64; gi = gi + 1) begin : G_CFG
        assign cfg_bus[gi*32 +: 32] = cfg[gi];
    end endgenerate
    integer ci;
    initial for (ci = 0; ci < 64; ci = ci + 1) cfg[ci] = 32'd0;

    reg [2:0]  st;
    reg [31:0] rsp_data;
    reg        mw_en, start_p;
    reg [4:0]  mw_id;
    reg [26:0] mw_addr;
    reg [31:0] mw_data;
    reg [OUT_AW-1:0] out_rd_addr;
    wire       busy;
    wire [31:0] cycle_cnt, out_rd_data, sum_rd_data;
    reg  [9:0]  sum_rd_addr;
    reg         sel_sum;
    initial begin st = ST_IDLE; mw_en = 0; start_p = 0; out_rd_addr = 0; sum_rd_addr = 0; sel_sum = 0; end

    wire [6:0] f7 = cmd_payload_function_id[9:3];

    assign cmd_ready             = (st == ST_IDLE);
    assign rsp_valid             = (st == ST_RSP);
    assign rsp_payload_outputs_0 = rsp_data;

    always @(posedge clk) begin
        mw_en   <= 1'b0;
        start_p <= 1'b0;
        if (reset) st <= ST_IDLE;
        else case (st)
        ST_IDLE: if (cmd_valid) begin
            rsp_data <= 32'd0;
            st <= ST_RSP;
            case (f7)
            F_PING:   rsp_data <= 32'hD5C00001;
            F_CFG:    cfg[cmd_payload_inputs_0[5:0]] <= cmd_payload_inputs_1;
            F_MEMW:   begin mw_en <= 1'b1; mw_id <= cmd_payload_inputs_0[31:27];
                            mw_addr <= cmd_payload_inputs_0[26:0]; mw_data <= cmd_payload_inputs_1; end
            F_START:  start_p <= 1'b1;
            F_STATUS: rsp_data <= {31'd0, busy | start_p};
            F_CYCLES: rsp_data <= cycle_cnt;
            F_OUTRD:  begin out_rd_addr <= cmd_payload_inputs_0[OUT_AW-1:0]; sel_sum <= 1'b0; st <= ST_RD1; end
            F_SUMRD:  begin sum_rd_addr <= cmd_payload_inputs_0[9:0]; sel_sum <= 1'b1; st <= ST_RD1; end
            F_WAIT:   st <= (busy | start_p) ? ST_WAIT : ST_RSP;
            default:  ;
            endcase
        end
        ST_RD1: st <= ST_RD2;
        ST_RD2: begin rsp_data <= sel_sum ? sum_rd_data : out_rd_data; st <= ST_RSP; end
        ST_WAIT: if (!busy && !start_p) st <= ST_RSP;
        ST_RSP: if (rsp_ready) st <= ST_IDLE;
        default: st <= ST_IDLE;
        endcase
    end

    dsc_core #(.NPE(56), .MAXM_AW(10), .PAW(7), .IF_AW(10), .EXW_AW(13), .OUT_AW(OUT_AW)) u_core (
        .clk(clk), .reset(reset), .cfg_bus(cfg_bus), .start(start_p), .busy(busy),
        .cycle_cnt(cycle_cnt), .mw_en(mw_en), .mw_id(mw_id), .mw_addr(mw_addr), .mw_data(mw_data),
        .out_rd_addr(out_rd_addr), .out_rd_data(out_rd_data), .sum_rd_addr(sum_rd_addr), .sum_rd_data(sum_rd_data));
endmodule
