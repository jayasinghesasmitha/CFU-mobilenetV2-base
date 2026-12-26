"""fused_check.py -- after every picture: did the fused CFU really do the work it is supposed to do?

The CFU busy cycles depend only on the layer sizes, never on the picture, so every correct inference must report exactly
the same numbers.  A wrong count means that a block fell back to the CPU, the CFU was not used, or cfu.v is another version.
The reference values come from this project's cfu.v (scripts/run_host_test.sh prints them again)."""
import re

MODEL = "MobileNetV3-small-minimalistic"
N_BLOCKS = 10                 # inverted-residual blocks in src/fused_plan.h
N_REMAP = 3                   # stem 3x3 conv, first block (depthwise + 1x1), head 1x1 conv
HW_BLOCKS = 2664689           # CFU busy cycles of the 10 fused blocks
HW_ALL = 3821867             # ... plus the 3 remapped layers


def remapped_layers(profile):
    """number of remapped layers from the firmware's own report ('Remapped layers on the same CFU ...: 3')"""
    for ln in profile:
        m = re.search(r"Remapped layers on the same CFU.*:\s*(\d+)", ln)
        if m:
            return int(m.group(1))
    return 0


def check(result):
    """-> (ok, one-line text, number of remapped layers).  ok is None when the firmware was built with CPU_ONLY=1."""
    f = result.get("fused")
    nr = remapped_layers(result.get("profile", []))
    if not f:
        return False, "no @@FUSED line from the board", nr
    if f.get("enabled", 1) == 0:
        return None, "not applicable (firmware built with CPU_ONLY=1)", nr
    want_remap = f.get("remap", 1)
    bad = []
    if f.get("blocks") != N_BLOCKS:
        bad.append("%s of %d blocks fused" % (f.get("blocks"), N_BLOCKS))
    if f.get("hw_cycles") != HW_BLOCKS:
        bad.append("block cycles %s, expected %d" % (f.get("hw_cycles"), HW_BLOCKS))
    if nr != (N_REMAP if want_remap else 0):
        bad.append("%d remapped layers, expected %d" % (nr, N_REMAP if want_remap else 0))
    want_all = HW_ALL if want_remap else HW_BLOCKS
    if f.get("all_hw_cycles") != want_all:
        bad.append("total CFU cycles %s, expected %d" % (f.get("all_hw_cycles"), want_all))
    if bad:
        return False, "PROBLEM - " + "; ".join(bad), nr
    return True, "OK - %d/%d blocks%s ran on the CFU with the expected cycle counts" % (
        N_BLOCKS, N_BLOCKS, " + %d/%d remapped layers" % (N_REMAP, N_REMAP) if want_remap else ""), nr


def report_lines(result, where="board"):
    """the 'cycles' lines printed for every picture"""
    out = []
    f = result.get("fused")
    if result.get("cycles"):
        c = result["cycles"]
        if where == "renode":
            out.append("whole-model cycles : {:,}   (Renode estimate, NOT a performance number)".format(c))
        else:
            out.append("whole-model cycles : {:,}   (= {:.1f} ms at 75 MHz)".format(c, c / 75e3))
    if f:
        out.append("fused CFU          : {}/{} blocks, CFU busy {:,} cycles; {} remapped layers, CFU busy {:,} cycles".format(
            f.get("blocks", 0), N_BLOCKS, f.get("hw_cycles", 0), remapped_layers(result.get("profile", [])),
            f.get("all_hw_cycles", 0) - f.get("hw_cycles", 0)))
    out.append("fused check        : " + check(result)[1])
    return out


def csv_fields(result):
    f = result.get("fused") or {}
    ok, _, nr = check(result)
    return dict(fused_blocks=f.get("blocks"), fused_hw_cycles=f.get("hw_cycles"), fused_cpu_cycles=f.get("cpu_cycles"),
                remapped_layers=nr, all_cfu_cycles=f.get("all_hw_cycles"), fused_check={True: "OK", False: "PROBLEM", None: "n/a"}[ok])
