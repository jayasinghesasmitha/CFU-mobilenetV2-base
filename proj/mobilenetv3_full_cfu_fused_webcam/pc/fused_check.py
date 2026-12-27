"""fused_check.py -- after every picture: did the fused CFU really do the work it is supposed to do?

The CFU busy cycles depend only on the layer sizes, never on the picture, so every correct inference must report exactly
the same number.  A wrong count means that a block fell back to the CPU, the CFU was not used, or cfu.v is another version.
The reference values come from this project's cfu.v (scripts/run_host_test.sh prints them again)."""
import re

N_BLOCKS = 10                 # inverted-residual blocks in src/fused_plan.h
N_K5 = 8                      # ... of which use the 5x5 depthwise
N_SE = 8                      # ... of which use squeeze-and-excite (two CFU passes)
HW_BLOCKS = 10024685          # CFU busy cycles of the 10 blocks


def block_kinds(profile):
    """(5x5 blocks, squeeze-and-excite blocks) that ran, from the firmware's own report"""
    for ln in profile:
        m = re.search(r"Blocks run on CFU.*\((\d+) with 5x5 depthwise, (\d+) with squeeze", ln)
        if m:
            return int(m.group(1)), int(m.group(2))
    return 0, 0


def check(result):
    """-> (ok, one-line text)"""
    f = result.get("fused")
    if not f:
        return False, "PROBLEM - no @@FUSED line from the board"
    k5, se = block_kinds(result.get("profile", []))
    bad = []
    if f.get("blocks") != N_BLOCKS:
        bad.append("%s of %d blocks fused" % (f.get("blocks"), N_BLOCKS))
    if k5 != N_K5:
        bad.append("%d blocks with 5x5 depthwise, expected %d" % (k5, N_K5))
    if se != N_SE:
        bad.append("%d blocks with squeeze-and-excite, expected %d" % (se, N_SE))
    if f.get("hw_cycles") != HW_BLOCKS:
        bad.append("CFU cycles %s, expected %d" % (f.get("hw_cycles"), HW_BLOCKS))
    if bad:
        return False, "PROBLEM - " + "; ".join(bad)
    return True, "OK - %d/%d blocks (%d with 5x5, %d with squeeze-excite) ran on the CFU with the expected cycle count" % (
        N_BLOCKS, N_BLOCKS, N_K5, N_SE)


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
        out.append("fused CFU          : {}/{} blocks, CFU busy {:,} cycles".format(f.get("blocks", 0), N_BLOCKS, f.get("hw_cycles", 0)))
    out.append("fused check        : " + check(result)[1])
    return out


def csv_fields(result):
    f = result.get("fused") or {}
    k5, se = block_kinds(result.get("profile", []))
    return dict(fused_blocks=f.get("blocks"), fused_hw_cycles=f.get("hw_cycles"), fused_cpu_cycles=f.get("cpu_cycles"),
                blocks_5x5=k5, blocks_se=se, fused_check="OK" if check(result)[0] else "PROBLEM")
