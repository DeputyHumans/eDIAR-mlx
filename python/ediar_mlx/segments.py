"""Pure-Python compatibility utility from upstream eDIAR (Apache-2.0)."""
STEP = 0.08


def frames_to_segments(frame_labels, gap_s=0.16):
    """per-80 ms-frame lists of speaker ids -> merged segments (gaps shorter than gap_s are bridged)"""
    open_, out = {}, []
    for t, labs in enumerate(list(frame_labels) + [[]]):
        for g in list(open_):
            if g not in labs and t * STEP - open_[g][1] >= gap_s: out.append((open_[g][0], open_[g][1], g)); del open_[g]
        for g in labs:
            open_[g] = (open_[g][0] if g in open_ else t * STEP, (t + 1) * STEP)
    out += [(a, b, g) for g, (a, b) in open_.items()]
    return sorted(out)
