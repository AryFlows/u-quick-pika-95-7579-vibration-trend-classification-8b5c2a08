"""Frost Vibration: classify a vibration series and estimate its change onset.

Reads one JSON line per case from MAKEFUN_INPUT_DIR/<id>.in and writes one
JSON line per case to MAKEFUN_OUTPUT_DIR/<id>.out with the same stem.
Standard library only.

Method (all in log space, where level changes are multiplicative):
  1. Floor readings (low values logged while the sensor is inactive) are
     separated from active readings by the largest multiplicative gap in the
     lower half of the value distribution, falling back to a percentile rule.
  2. Rules A/B for insufficient_data are applied on the active readings.
  3. Isolated glitches are removed for level estimation (they still count
     as active readings for rules A/B).
  4. The active series is binned into chunk medians; a change-point search
     compares a flat model against a step model (two constants) and a rise
     model (constant, then a line) using prefix sums.
  5. A spike is an elevated run that returns to near the baseline; a tail
     departure of 2-5 readings is rule C (insufficient_data).
  6. The onset is refined on the raw readings near the coarse change point.
"""

import json
import math
import os
import sys

LOG = math.log
EXP = math.exp

# --- thresholds (tuned on the 8 public examples + synthetic cases) ---
FLOOR_GAP_RATIO = 2.5      # a multiplicative gap this big marks the floor cluster
FLOOR_P60_FRAC = 0.30      # fallback: values below this x P60 are floor
MIN_ACTIVE = 15            # rule A: fewer active readings -> insufficient_data
MIN_SPAN_DAYS = 14.0       # rule B: active span under this -> insufficient_data
PRE_MIN_COUNT = 6          # confirmed change: readings strictly before onset
PRE_MIN_SPAN = 10.0        #   spanning at least this many days
POST_MIN_COUNT = 7         # confirmed change: readings at/after onset
POST_MIN_SPAN = 14.0       #   spanning at least this many days
STEP_MIN_RATIO = 1.15      # a level move must be at least this big
FIT_MIN_IMPROVE = 0.30     # change model must cut flat-model error by this
GLITCH_LOG = 0.90          # |log v - local median| above this is a glitch
GLITCH_NEAR = 0.35         # neighbours must be within this of the median
SPIKE_MIN_RATIO = 1.4      # elevation above baseline for a spike
SPIKE_MIN_READINGS = 5     # a spike needs at least this many readings
SPIKE_MIN_SPAN = 2.5       #   spanning at least this many days
RECOVER_MAX_RATIO = 1.45   # late level must be under this x baseline
RECOVER_PEAK_FRAC = 0.75   #   and under this fraction of the peak
TAIL_MIN_RATIO = 1.5       # tail departure elevation for rule C
TAIL_MAX_DAYS = 7.0        # rule C time window
MAX_CHUNKS = 120           # bins for the coarse change-point search
CHUNK_MIN_READINGS = 8     # aim for about this many readings per chunk


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def percentile(sorted_vals, q):
    """q in [0, 1]; sorted_vals must already be sorted."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def detect_floor(values):
    """Return a floor threshold; values <= threshold are floor readings.

    Floor readings are the sensor's inactive-period values: near zero
    compared with the series' own high level. A genuine step's lower
    plateau is NOT near zero (a 4x step's pre level is 25% of its post
    level), so the threshold is tied to a high percentile of the series
    and a candidate gap is only accepted when its lower cluster sits
    below that threshold.
    """
    s = sorted(values)
    n = len(s)
    if n < 4:
        return 0.0
    ref = percentile(s, 0.95)
    cand = 0.15 * ref
    # Largest multiplicative gap in the lower part of the distribution.
    best_i = -1
    best_ratio = 1.0
    top = int(0.75 * n)
    for i in range(1, top):
        lo = s[i]
        hi = s[i + 1]
        if lo <= 0:
            continue
        ratio = hi / lo
        if ratio > best_ratio:
            best_ratio = ratio
            best_i = i
    if best_i >= 1 and best_ratio > FLOOR_GAP_RATIO and s[best_i] <= cand:
        upper = s[best_i + 1:]
        if len(upper) >= 5 and median(upper) > 3.0 * s[best_i]:
            return s[best_i]
    # Fallback: a real cluster of values at or below the candidate level.
    frac = sum(1 for v in s if v <= cand) / n
    if 0.02 <= frac <= 0.95:
        return cand
    return 0.0


def remove_glitches(times, logs):
    """Drop isolated single readings far from their chunk median.

    A reading is a glitch when it deviates from its chunk's median by more
    than GLITCH_LOG while both neighbours sit close to that median, so a
    genuine step or ramp (where neighbours deviate too) is never removed.
    Returns the indices to keep.
    """
    n = len(times)
    if n < 5:
        return list(range(n))
    chunk_n = max(1, min(MAX_CHUNKS, n // CHUNK_MIN_READINGS))
    per = max(1, n // chunk_n)
    keep = []
    for i in range(n):
        lo = (i // per) * per
        hi = min(lo + per, n)
        med = median(logs[lo:hi])
        if abs(logs[i] - med) > GLITCH_LOG:
            near = True
            for j in (i - 1, i + 1):
                if 0 <= j < n and abs(logs[j] - med) > GLITCH_NEAR:
                    near = False
                    break
            if near:
                continue  # glitch: drop it from level estimation
        keep.append(i)
    return keep


def make_chunks(times, logs):
    """Bin readings into chunk medians.

    Returns lists of (median time, median log value, count). Chunk size is
    count-based so sparse and dense series get comparable resolution.
    """
    n = len(times)
    if n == 0:
        return [], [], []
    n_chunks = max(1, min(MAX_CHUNKS, n // CHUNK_MIN_READINGS))
    per = max(1, n // n_chunks)
    ct, cm, cw = [], [], []
    for start in range(0, n, per):
        end = min(start + per, n)
        ct.append(median(times[start:end]))
        cm.append(median(logs[start:end]))
        cw.append(end - start)
    return ct, cm, cw


def prefix_sums(ct, cm, cw):
    """Prefix sums of chunk weights, times and log values for O(1) fits."""
    b = len(ct)
    pw = [0.0] * (b + 1)
    pwt = [0.0] * (b + 1)
    pwtt = [0.0] * (b + 1)
    pwm = [0.0] * (b + 1)
    pwtm = [0.0] * (b + 1)
    pwmm = [0.0] * (b + 1)
    for j in range(b):
        w = float(cw[j])
        t = ct[j]
        m = cm[j]
        pw[j + 1] = pw[j] + w
        pwt[j + 1] = pwt[j] + w * t
        pwtt[j + 1] = pwtt[j] + w * t * t
        pwm[j + 1] = pwm[j] + w * m
        pwtm[j + 1] = pwtm[j] + w * t * m
        pwmm[j + 1] = pwmm[j] + w * m * m
    return pw, pwt, pwtt, pwm, pwtm, pwmm


def range_sums(p, a, b):
    return p[b] - p[a]


def const_sse(pw, pwm, pwmm, a, b):
    w = range_sums(pw, a, b)
    if w <= 0:
        return 0.0
    wm = range_sums(pwm, a, b)
    wmm = range_sums(pwmm, a, b)
    return max(0.0, wmm - wm * wm / w)


def line_sse(pw, pwt, pwtt, pwm, pwtm, pwmm, a, b):
    """Weighted least-squares line SSE over chunks [a, b)."""
    w = range_sums(pw, a, b)
    if w <= 0:
        return 0.0
    wt = range_sums(pwt, a, b)
    wtt = range_sums(pwtt, a, b)
    wm = range_sums(pwm, a, b)
    wtm = range_sums(pwtm, a, b)
    wmm = range_sums(pwmm, a, b)
    det = w * wtt - wt * wt
    if det <= 1e-12:
        return const_sse(pw, pwm, pwmm, a, b)
    slope = (w * wtm - wt * wm) / det
    inter = (wm - slope * wt) / w
    sse = (wmm - 2.0 * inter * wm - 2.0 * slope * wtm
           + inter * inter * w + 2.0 * inter * slope * wt
           + slope * slope * wtt)
    return max(0.0, sse)


def search_change(ct, cm, cw, raw_t):
    """Best step and rise fits over the chunk medians.

    Spans are measured on the RAW readings (first/last reading of each
    segment), not on chunk median times: a segment spanning exactly 14
    days has chunk medians only ~11 days apart, which would wrongly
    reject a valid change at the boundary.

    Returns (flat_sse, step (sse, k, pre_log, post_log),
             rise (sse, k, slope, post_end_log, late_slope)).
    """
    b = len(ct)
    pw, pwt, pwtt, pwm, pwtm, pwmm = prefix_sums(ct, cm, cw)
    flat = const_sse(pw, pwm, pwmm, 0, b)
    best_step = (float("inf"), -1, 0.0, 0.0)
    best_rise = (float("inf"), -1, 0.0, 0.0, 0.0)
    total_w = pw[b]
    # raw index of the first reading in chunk k
    first_idx = [0] * (b + 1)
    for j in range(b):
        first_idx[j + 1] = first_idx[j] + cw[j]
    for k in range(1, b):
        pre_w = pw[k]
        post_w = total_w - pre_w
        if pre_w < PRE_MIN_COUNT or post_w < POST_MIN_COUNT:
            continue
        pre_span = raw_t[first_idx[k] - 1] - raw_t[0]
        post_span = raw_t[-1] - raw_t[first_idx[k]]
        if pre_span < PRE_MIN_SPAN:
            continue
        if post_span < POST_MIN_SPAN:
            continue
        # step: two constants
        sse_step = const_sse(pw, pwm, pwmm, 0, k) + const_sse(pw, pwm, pwmm, k, b)
        pre_log = pwm[k] / pre_w
        post_log = (pwm[b] - pwm[k]) / post_w
        if sse_step < best_step[0]:
            best_step = (sse_step, k, pre_log, post_log)
        # rise: constant before, line after
        sse_rise = const_sse(pw, pwm, pwmm, 0, k) + line_sse(
            pw, pwt, pwtt, pwm, pwtm, pwmm, k, b)
        w = post_w
        wt = pwt[b] - pwt[k]
        wtt = pwtt[b] - pwtt[k]
        wm = pwm[b] - pwm[k]
        wtm = pwtm[b] - pwtm[k]
        det = w * wtt - wt * wt
        slope = 0.0
        end_log = post_log
        if det > 1e-12:
            slope = (w * wtm - wt * wm) / det
            inter = (wm - slope * wt) / w
            end_log = inter + slope * ct[b - 1]
        # late slope: the post segment's slope EXCLUDING its first chunk.
        # The first post chunk can straddle the change (its median sits
        # between the old and new levels), which makes a step look like
        # a gradual rise; the slope after that chunk tells the truth.
        late_slope = slope
        if b - (k + 1) >= 2:
            w2 = range_sums(pw, k + 1, b)
            wt2 = range_sums(pwt, k + 1, b)
            wtt2 = range_sums(pwtt, k + 1, b)
            wm2 = range_sums(pwm, k + 1, b)
            wtm2 = range_sums(pwtm, k + 1, b)
            det2 = w2 * wtt2 - wt2 * wt2
            if det2 > 1e-12:
                late_slope = (w2 * wtm2 - wt2 * wm2) / det2
        if sse_rise < best_rise[0]:
            best_rise = (sse_rise, k, slope, end_log, late_slope)
    return flat, best_step, best_rise


def find_spike(ct, cm, cw, times, logs):
    """Look for an elevated run that returns to near the baseline.

    Works on the raw (glitch-cleaned) readings, not chunk medians: a
    narrow spike is diluted away by chunk medians when it does not
    align with chunk boundaries. A 3-reading rolling median first
    removes isolated dips so one noisy reading cannot split a run,
    and also removes isolated glitch readings from forming a run.
    The post-onset group runs from the first elevated reading to the
    end of the series (a spike's recovery readings belong to it), so
    its span is measured from the run start, not from the end of the
    elevation. Returns the onset time or None.
    """
    n = len(times)
    if n < 10:
        return None
    early_n = max(6, n // 7)
    base = median(logs[:early_n])
    spike_level = base + LOG(SPIKE_MIN_RATIO)
    sm = [median(logs[max(0, i - 1):i + 2]) for i in range(n)]
    i = 0
    while i < n:
        if sm[i] > spike_level:
            a = i
            while i < n and sm[i] > spike_level:
                i += 1
            b = i - 1  # last elevated reading
            run_w = b - a + 1
            run_span = times[b] - times[a]
            if run_w >= SPIKE_MIN_READINGS and run_span >= SPIKE_MIN_SPAN:
                pre_w = a
                pre_span = times[a - 1] - times[0] if a > 0 else 0.0
                # post-onset group: from the run start to the series end
                post_w = n - a
                post_span = times[-1] - times[a]
                # recovery: the last few readings must sit near the baseline
                late = median(logs[max(0, n - 7):])
                peak = median(logs[a:b + 1])
                if (pre_w >= PRE_MIN_COUNT and pre_span >= PRE_MIN_SPAN
                        and post_w >= POST_MIN_COUNT
                        and post_span >= POST_MIN_SPAN
                        and late < base + LOG(RECOVER_MAX_RATIO)
                        and late < peak + LOG(RECOVER_PEAK_FRAC)):
                    return times[a]
            continue
        i += 1
    return None


def refine_step_onset(times, logs, coarse_t):
    """Best raw two-mean split near coarse_t; onset is the split midpoint."""
    n = len(times)
    if n < 2:
        return times[0] if n else 0.0
    # the coarse chunk spans some time; search a window twice that wide,
    # scaled to the series span so a slow rise on a long series can
    # still be reached when the coarse split sits far from the onset
    span = max(30.0, min(150.0, 0.3 * (times[-1] - times[0])))
    pref = [0.0] * (n + 1)
    pref2 = [0.0] * (n + 1)
    for i in range(n):
        pref[i + 1] = pref[i] + logs[i]
        pref2[i + 1] = pref2[i] + logs[i] * logs[i]

    def sse(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = pref[b] - pref[a]
        s2 = pref2[b] - pref2[a]
        return max(0.0, s2 - s * s / cnt)

    best = (float("inf"), -1)
    for k in range(1, n):
        if times[k] < coarse_t - span or times[k] > coarse_t + span:
            continue
        if k < PRE_MIN_COUNT or n - k < POST_MIN_COUNT:
            continue
        if times[k - 1] - times[0] < PRE_MIN_SPAN:
            continue
        if times[n - 1] - times[k] < POST_MIN_SPAN:
            continue
        total = sse(0, k) + sse(k, n)
        if total < best[0]:
            best = (total, k)
    if best[1] < 0:
        return coarse_t
    k = best[1]
    return 0.5 * (times[k - 1] + times[k])


def refine_rise_onset(times, logs, coarse_t):
    """Best breakpoint of a CONTINUOUS two-line fit near coarse_t, in log
    space, fitted to chunk medians, taking the MEDIAN of the fits at
    three chunk sizes (8, 12 and 16 readings per chunk).

    The rise is exponential in amplitude (linear in log), and the pre
    segment carries its own drift plus two alternating operating levels
    that switch in blocks of a week or so. Fitting the continuous model
    (two lines meeting at the breakpoint) to raw readings lets the fit
    read a switch from the low block to the high block as the kink and
    land a week early; a discontinuous fit lets the pre line tilt up and
    swallow the early rise and land a week late. Chunk medians average
    over a block switch, so the kink lands where the slope actually
    changes — but any single chunk size can still be fooled by a switch
    landing on a chunk boundary, so the median of three sizes is used.
    Basis: [1, min(t, c), max(0, t-c)].
    """
    import bisect
    n = len(times)
    if n < 2:
        return times[0] if n else 0.0
    span = max(30.0, min(150.0, 0.3 * (times[-1] - times[0])))

    def solve3(m, r):
        """Gaussian elimination with partial pivoting on a 3x3 system."""
        a = [row[:] + [r[i]] for i, row in enumerate(m)]
        for col in range(3):
            piv = max(range(col, 3), key=lambda i: abs(a[i][col]))
            if abs(a[piv][col]) < 1e-12:
                return None
            a[col], a[piv] = a[piv], a[col]
            for i in range(col + 1, 3):
                f = a[i][col] / a[col][col]
                for j in range(col, 4):
                    a[i][j] -= f * a[col][j]
        x = [0.0, 0.0, 0.0]
        for i in (2, 1, 0):
            s = a[i][3] - sum(a[i][j] * x[j] for j in range(i + 1, 3))
            x[i] = s / a[i][i]
        return x

    def fit_at(per):
        ct, cm, cw = [], [], []
        for start in range(0, n, per):
            end = min(start + per, n)
            ct.append(median(times[start:end]))
            cm.append(median(logs[start:end]))
            cw.append(end - start)
        b = len(ct)
        if b < 4:
            return None
        cands = [ct[i] for i in range(b)
                 if coarse_t - span <= ct[i] <= coarse_t + span]
        if not cands:
            return None
        pref_w = [0.0] * (b + 1)
        pref_t = [0.0] * (b + 1)
        pref_tt = [0.0] * (b + 1)
        pref_x = [0.0] * (b + 1)
        pref_tx = [0.0] * (b + 1)
        pref_xx = [0.0] * (b + 1)
        for j in range(b):
            w = float(cw[j])
            t = ct[j]
            x = cm[j]
            pref_w[j + 1] = pref_w[j] + w
            pref_t[j + 1] = pref_t[j] + w * t
            pref_tt[j + 1] = pref_tt[j] + w * t * t
            pref_x[j + 1] = pref_x[j] + w * x
            pref_tx[j + 1] = pref_tx[j] + w * t * x
            pref_xx[j + 1] = pref_xx[j] + w * x * x
        best = (float("inf"), None)
        for c in cands:
            k = bisect.bisect_left(ct, c)
            if k < 2 or b - k < 2:
                continue
            n2 = pref_w[b] - pref_w[k]
            st1 = pref_t[k]
            stt1 = pref_tt[k]
            sx1 = pref_x[k]
            stx1 = pref_tx[k]
            sxx1 = pref_xx[k]
            st2 = pref_t[b] - pref_t[k]
            stt2 = pref_tt[b] - pref_tt[k]
            sx2 = pref_x[b] - pref_x[k]
            stx2 = pref_tx[b] - pref_tx[k]
            sxx2 = pref_xx[b] - pref_xx[k]
            su = st2 - c * n2
            suu = stt2 - 2.0 * c * st2 + c * c * n2
            sux = stx2 - c * sx2
            sf2 = st1 + c * n2
            sf22 = stt1 + c * c * n2
            sf23 = c * su
            sx = sx1 + sx2
            sf2x = stx1 + c * sx2
            m = [[float(pref_w[b]), sf2, su],
                 [sf2, sf22, sf23],
                 [su, sf23, suu]]
            beta = solve3(m, [sx, sf2x, sux])
            if beta is None:
                continue
            if beta[2] <= 0:
                continue  # post segment must keep rising
            sse = (sxx1 + sxx2
                   - (beta[0] * sx + beta[1] * sf2x + beta[2] * sux))
            if sse < best[0]:
                best = (max(0.0, sse), c)
        return best[1]

    estimates = [c for c in (fit_at(8), fit_at(12), fit_at(16))
                 if c is not None]
    if not estimates:
        return coarse_t
    ensemble = median(estimates)
    # Second opinion: the first sustained exceedance of the pre level,
    # back-extrapolated with the early post slope. The chunk fit is
    # biased early on a slowing (concave) rise, while the exceedance
    # estimator is biased early when the pre level oscillates; each is
    # accurate when the other fails, and neither runs late, so the later
    # of the two is the safer onset. One exception: when the pre level
    # is steady (small spread) and the ensemble runs more than 8 days
    # past the exceedance, the chunk fit's time resolution has failed
    # (sparse readings after floor removal) and the exceedance is right.
    exceed = exceedance_onset(times, logs)
    if exceed is not None:
        pre_n = max(6, n // 4)
        pre_logs = logs[:pre_n]
        pre_mean = sum(pre_logs) / len(pre_logs)
        pre_var = sum((x - pre_mean) ** 2 for x in pre_logs) / len(pre_logs)
        pre_spread = math.sqrt(max(0.0, pre_var))
        if pre_spread < 0.10 and ensemble - exceed > 8.0:
            return exceed
        return max(ensemble, exceed)
    return ensemble


def exceedance_onset(times, logs):
    """First sustained exceedance of the pre level, back-extrapolated.

    The pre level is the 75th percentile of the first quarter of the
    readings (the high operating level, so a high-level block alone does
    not trigger it). The trigger is the first index whose next seven
    readings have a median above 1.15x that level; the onset is the
    trigger time minus the time the early post slope needs to climb
    15%, which removes the delay of waiting for the exceedance.
    Returns None when the series never sustains such an exceedance.
    """
    n = len(times)
    if n < 10:
        return None
    pre_n = max(6, n // 4)
    pre = percentile(sorted(logs[:pre_n]), 0.75)
    thr = pre + LOG(1.15)
    i = 0
    while i + 7 <= n:
        if median(logs[i:i + 7]) > thr:
            break
        i += 1
    else:
        return None
    t_ex = times[i]
    j = i
    while j < n and times[j] - t_ex <= 10.0:
        j += 1
    if j - i < 3:
        return t_ex
    seg_t = times[i:j]
    seg_x = logs[i:j]
    cnt = j - i
    st = sum(seg_t)
    stt = sum(x * x for x in seg_t)
    sx = sum(seg_x)
    stx = sum(a * b for a, b in zip(seg_t, seg_x))
    det = cnt * stt - st * st
    if abs(det) < 1e-12:
        return t_ex
    slope = (cnt * stx - st * sx) / det
    if slope <= 0.005:
        return t_ex
    return t_ex - LOG(1.15) / slope


def tail_departure(times, logs, base_log):
    """True when the elevation is confined to the last week of the series:
    the readings in the week BEFORE the last week still sit at the
    baseline, so whatever is high at the end is a tail departure, not a
    confirmed change. (A confirmed change has a post-onset group spanning
    at least 14 days, so its elevation reaches back past the last week.)
    """
    if len(times) < 3:
        return False
    t_last = times[-1]
    seg = [x for t, x in zip(times, logs)
           if t_last - 14.0 <= t <= t_last - 7.0]
    if len(seg) < 3:
        return False
    return median(seg) < base_log + LOG(1.15)


def is_return(ct, cm, onset_t, post_log):
    """True when the post-change level only returns to a level the series
    already sustained well before the change: the level just before the
    change is much lower, an earlier regime sat at (or above) the new
    level for at least two chunks, and the new level does not exceed
    that earlier regime by more than 25%.
    """
    pre_chunks = [m for t, m in zip(ct, cm) if onset_t - 25 <= t < onset_t]
    if not pre_chunks:
        return False
    pre_base = median(pre_chunks)
    earlier = [m for t, m in zip(ct, cm) if t < onset_t - 10]
    if not earlier:
        return False
    earlier_high = max(earlier)
    sustained = sum(1 for m in earlier
                    if m >= earlier_high - LOG(1.2)) >= 2
    return (sustained
            and earlier_high >= pre_base + LOG(1.25)
            and post_log <= earlier_high + LOG(1.25))


def tail_rule_c(times, logs, base_log):
    """Rule C: a clear upward departure only at the very end.

    times/logs are the glitch-cleaned active readings; base_log is the
    early baseline. Returns True when rule C applies.
    """
    n = len(times)
    if n < 3:
        return False
    # trailing run of elevated readings
    r = 0
    while r < n and logs[n - 1 - r] > base_log + LOG(TAIL_MIN_RATIO):
        r += 1
    if r < 2 or r > 5:
        return False
    first_tail_i = n - r
    first_tail_t = times[first_tail_i]
    # the tail run must not be falling (a restart transient decays)
    if r >= 3:
        first_half = median(logs[first_tail_i:first_tail_i + r // 2 + 1])
        second_half = median(logs[first_tail_i + r // 2:])
        if second_half < first_half - LOG(1.33):
            return False
    # a return to an earlier high regime does not trigger C
    earlier = logs[:first_tail_i]
    if earlier and median(earlier[-max(1, len(earlier) // 4):]) > base_log + LOG(1.5):
        # the tail level was already seen before: a return, not a departure
        tail_level = median(logs[first_tail_i:])
        if tail_level < median(earlier) + LOG(1.25):
            return False
    # time condition, using full active timestamps (glitches included is
    # approximated here by the cleaned list; glitches are single readings
    # and shift the midpoint by at most a day or two)
    last_pre_t = times[first_tail_i - 1] if first_tail_i > 0 else times[0]
    mid = 0.5 * (last_pre_t + first_tail_t)
    return (times[-1] - mid) < TAIL_MAX_DAYS


def classify(timestamps, values):
    """Return (label, onset_time)."""
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None
    # --- floor separation ---
    floor_thr = detect_floor(values)
    act_t = []
    act_v = []
    for t, v in zip(timestamps, values):
        if v > floor_thr and v > 0:
            act_t.append(t)
            act_v.append(v)
    # --- rules A / B (glitches count as active readings) ---
    if len(act_t) < MIN_ACTIVE:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None
    act_logs = [LOG(v) for v in act_v]
    # --- glitch removal for level estimation ---
    keep = remove_glitches(act_t, act_logs)
    ct_t = [act_t[i] for i in keep]
    ct_l = [act_logs[i] for i in keep]
    ct_v = [act_v[i] for i in keep]
    if len(ct_t) < MIN_ACTIVE:
        # too few readings survive: fall back to the full active list
        ct_t, ct_l, ct_v = act_t, act_logs, act_v
    # baseline: early readings
    early_n = max(6, len(ct_l) // 7)
    base_log = median(ct_l[:early_n])
    # --- spike check first (an elevated run that recovers) ---
    ct, cm, cw = make_chunks(ct_t, ct_l)
    spike_onset = find_spike(ct, cm, cw, ct_t, ct_l)
    if spike_onset is not None:
        # refine: midpoint between the last pre-spike and first spiked
        # reading, searching only around the detected run -- an early
        # high reading elsewhere in the series is not the spike.
        import bisect
        onset = spike_onset
        i0 = max(0, bisect.bisect_left(ct_t, spike_onset) - 2)
        for i in range(i0, len(ct_t)):
            if ct_l[i] > base_log + LOG(SPIKE_MIN_RATIO):
                if i > 0:
                    onset = 0.5 * (ct_t[i - 1] + ct_t[i])
                else:
                    onset = ct_t[i]
                break
        return "spike_recovery", onset
    # --- change-point search: step vs rise ---
    flat, best_step, best_rise = search_change(ct, cm, cw, ct_t)
    step_sse, step_k, pre_log, post_log = best_step
    rise_sse, rise_k, rise_slope, rise_end, late_slope = best_rise
    best_sse = min(step_sse, rise_sse)
    if flat > 0 and (flat - best_sse) / flat >= FIT_MIN_IMPROVE:
        # A line always fits at least as well as a constant, so a rise
        # must beat the step model clearly AND its post segment must
        # genuinely keep rising past the first post chunk (a flat post
        # segment is a step, however much the extra parameter helps the
        # fit). A slowing rise still climbs a good fraction of the total
        # change across its post segment, while a plateau climbs almost
        # none of it.
        late_span = ct[-1] - ct[rise_k + 1] if rise_k + 1 < len(ct) else 0.0
        rise_range = late_slope * late_span
        # Late rise by level: the post segment's last chunks vs its
        # first chunks (after the straddling chunk). A slowing rise
        # flattens so its fitted slope understates the climb, but its
        # end level is still above its start level; a plateau is not.
        post_chunks = cm[rise_k + 1:] if rise_k >= 0 else []
        post_t = ct[rise_k + 1:] if rise_k >= 0 else []
        late_level_rise = 0.0
        if len(post_chunks) >= 6:
            late_level_rise = (median(post_chunks[-3:])
                               - median(post_chunks[:3]))
        elif len(post_chunks) >= 4:
            late_level_rise = (median(post_chunks[-2:])
                               - median(post_chunks[:2]))
        # Concave post: steep early, flat late. A slowing rise climbs
        # most of its height in the first half of its post segment and
        # then levels off; a plateau with drift climbs at a steady rate
        # throughout, and a ramp step is flat after its ramp. The late
        # level must still have risen a little, so a ramp step (flat
        # after the ramp) does not qualify.
        concave_rise = False
        if len(post_chunks) >= 4 and len(post_t) == len(post_chunks):
            mid_t = 0.5 * (post_t[0] + post_t[-1])
            early = [(t, m) for t, m in zip(post_t, post_chunks)
                     if t <= mid_t]
            late = [(t, m) for t, m in zip(post_t, post_chunks)
                    if t > mid_t]
            if len(early) >= 2 and len(late) >= 2:
                def _slope(pairs):
                    n2 = len(pairs)
                    st = sum(p[0] for p in pairs)
                    stt = sum(p[0] * p[0] for p in pairs)
                    sx = sum(p[1] for p in pairs)
                    stx = sum(p[0] * p[1] for p in pairs)
                    det = n2 * stt - st * st
                    if abs(det) < 1e-12:
                        return 0.0
                    return (n2 * stx - st * sx) / det
                es = _slope(early)
                ls = _slope(late)
                concave_rise = (es > 0.003 and es >= 2.5 * max(ls, 0.001)
                                and late_level_rise >= LOG(1.10))
        rise_is_real = (rise_sse < 0.85 * step_sse and rise_slope > 0
                        and (rise_range >= 0.35 * (post_log - pre_log)
                             or late_level_rise >= LOG(1.22)
                             or concave_rise))
        kind = None
        onset = None
        post_level = post_log
        if rise_is_real and rise_end - pre_log >= LOG(1.20):
            kind = "sustained_rise"
            onset = refine_rise_onset(ct_t, ct_l, ct[rise_k])
            post_level = rise_end
        elif post_log - pre_log >= LOG(STEP_MIN_RATIO):
            kind = "step_stable"
            onset = refine_step_onset(ct_t, ct_l, ct[step_k])
            post_level = post_log
        if kind is not None:
            # A tail-only departure is not a confirmed change: the
            # readings in the week before the last week sit at the
            # baseline, so only the last few readings are high.
            if tail_departure(ct_t, ct_l, base_log):
                if tail_rule_c(ct_t, ct_l, base_log):
                    return "insufficient_data", None
                return "no_change", None
            # Returning to a level the series already sustained is not
            # a new change.
            if is_return(ct, cm, onset, post_level):
                return "no_change", None
            return kind, onset
    # --- rule C: tail-only departure ---
    if tail_rule_c(ct_t, ct_l, base_log):
        return "insufficient_data", None
    return "no_change", None


def process_case(data):
    timestamps = data.get("timestamps", [])
    values = data.get("values", [])
    label, onset = classify(timestamps, values)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = timestamps[0] if timestamps else 0.0
        onset = max(timestamps[0], min(timestamps[-1], float(onset)))
        return {"label": label, "onset_time": round(float(onset), 4)}
    return {"label": label, "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            result = process_case(data)
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
