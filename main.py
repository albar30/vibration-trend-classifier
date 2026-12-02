#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (JSON line with
``timestamps`` and ``values``) from MAKEFUN_INPUT_DIR and writes one JSON
line {"label": ..., "onset_time": ...} per case to MAKEFUN_OUTPUT_DIR.

Method (pure standard library, deterministic, no network):
  1. Work in log space (changes are multiplicative).
  2. Separate low "floor" readings logged during inactive periods from
     active readings by the lowest large gap in the sorted log values.
  3. Drop isolated sensor glitches (a reading far from both neighbours).
  4. Apply the insufficient-data rules (too few active readings, or an
     active span under 14 days).
  5. Find the strongest level change with a prefix-sum scan (best split
     by a two-sample t-like score), then test a second split for
     recovery, which separates spike_recovery from the lasting changes.
  6. Tell sustained_rise from step_stable by whether the post-change
     level keeps climbing in its later part.
  7. Estimate onset as the midpoint of the bracketing readings around
     the first persistent departure from baseline.
  8. A clear upward departure only at the very end, with 2-5 elevated
     readings and under 7 days from its midpoint to the last reading,
     is insufficient_data (rule C).
"""

import json
import math
import os
import statistics
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (log-space; a log difference of 0.15 is about a 16% move) ---
MIN_LOG_GAP_FLOOR = 0.35      # smallest log gap that can separate floor
FLOOR_MEDIAN_SEP = 1.00       # floor median must sit this far below active
FLOOR_MAX_VALUE = 0.20        # floor readings stay within this absolute band
MIN_CHANGE_LOG = 0.15         # smallest level move that counts as a change
MIN_T_SCORE = 5.0             # split significance (two-sample t-like)
GLITCH_LOG = 0.70             # deviation from both neighbours = glitch
NEIGHBOUR_AGREE = 0.35        # neighbours must agree this closely (log)
SPIKE_MIN_DAYS = 2.0          # elevation must last this long to be a spike
SPIKE_MIN_READINGS = 4        # ... and cover this many readings
RECOVERY_RATIO = 0.50         # end level back within this share of the peak


def _median(seq):
    return statistics.median(seq)


def _mad_sigma(values, centre):
    """Robust sigma from median absolute deviation."""
    if not values:
        return 0.0
    devs = [abs(v - centre) for v in values]
    return 1.4826 * _median(devs)


def detect_floor(times, logs):
    """Return a boolean mask: True where the reading is an active one.

    Low "floor" readings logged during inactive periods form a cluster
    far below the active level. Repeatedly take the largest gap in the
    sorted log values of the readings still active and cut below it
    when the low side sits far below the active median (a full log
    unit) and its largest value stays within the low absolute band
    the floor readings occupy (at most 0.2), so a genuine step or
    spike of a low-baseline series is never mistaken for a floor.
    Repeating the cut handles a floor cluster that itself has
    sub-levels (its internal gaps can exceed the gap to the active
    level).
    """
    n = len(logs)
    active = [True] * n
    if n < 4:
        return active
    for _ in range(3):
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 4:
            break
        order = sorted(idx, key=lambda i: logs[i])
        slogs = [logs[i] for i in order]
        gaps = [
            (slogs[k + 1] - slogs[k], k)
            for k in range(len(order) - 1)
        ]
        gaps.sort(reverse=True)
        cut = False
        for gap, k in gaps:
            if gap < MIN_LOG_GAP_FLOOR:
                break
            low_idx = order[: k + 1]
            high_idx = order[k + 1:]
            low_med = _median([logs[i] for i in low_idx])
            high_med = _median([logs[i] for i in high_idx])
            low_max = max(logs[i] for i in low_idx)
            if high_med - low_med < FLOOR_MEDIAN_SEP:
                continue
            if math.exp(low_max) > FLOOR_MAX_VALUE:
                continue
            for i in low_idx:
                active[i] = False
            cut = True
            break
        if not cut:
            break
    return active


def detect_glitches(times, logs, active):
    """Return a boolean mask: True where an active reading is a glitch.

    A glitch is isolated: it sits far from both neighbours while the
    neighbours agree with each other. A genuine step is never flagged
    because the neighbours on either side of the step disagree.
    """
    n = len(logs)
    glitch = [False] * n
    idx = [i for i in range(n) if active[i]]
    m = len(idx)
    if m < 3:
        return glitch
    for pos in range(m):
        i = idx[pos]
        if pos == 0 or pos == m - 1:
            continue
        prev_i = idx[pos - 1]
        next_i = idx[pos + 1]
        if abs(logs[next_i] - logs[prev_i]) > NEIGHBOUR_AGREE:
            continue
        centre = 0.5 * (logs[prev_i] + logs[next_i])
        if abs(logs[i] - centre) > GLITCH_LOG:
            glitch[i] = True
    # Endpoints have only one side, so compare each with its two
    # nearest neighbours: an end glitch (e.g. a lone high reading
    # as the very last value) would otherwise survive and, as the
    # tail of the series, fake a rule-C departure. The two
    # neighbours must agree, so a genuine step or rise starting
    # at the edge is never flagged: its neighbours disagree.
    for pos, nb in ((0, (1, 2)), (m - 1, (m - 2, m - 3))):
        i = idx[pos]
        a = idx[nb[0]]
        b = idx[nb[1]]
        if abs(logs[b] - logs[a]) > NEIGHBOUR_AGREE:
            continue
        centre = 0.5 * (logs[a] + logs[b])
        if abs(logs[i] - centre) > GLITCH_LOG:
            glitch[i] = True
    return glitch


def _prefix_sums(values):
    pref = [0.0]
    for v in values:
        pref.append(pref[-1] + v)
    return pref


def _noise_sigma_from_diffs(logs):
    """Robust noise scale from consecutive log-differences."""
    if len(logs) < 3:
        return 0.05
    diffs = [logs[i + 1] - logs[i] for i in range(len(logs) - 1)]
    med = _median(diffs)
    sig = _mad_sigma(diffs, med) / math.sqrt(2.0)
    return sig if sig > 0.005 else 0.005


def best_split(times, logs, sigma0, lo_count=6, hi_count=7, lo_span=10.0,
               hi_span=14.0, direction=0):
    """Strongest level split by a two-sample t-like score.

    direction: 0 = either way, 1 = upward only, -1 = downward only.
    Returns (score, split_index, diff) or None. The split index is the
    first index of the post segment. Constraints mirror the confirmed-
    change requirements (readings and spans on both sides). The score
    is the mean difference normalised by the noise scale, so it is
    comparable across cases with very different noise levels.
    """
    n = len(logs)
    if n < lo_count + hi_count:
        return None
    pref = _prefix_sums(logs)
    total = pref[n]
    best = None
    for k in range(lo_count, n - hi_count + 1):
        if times[k - 1] - times[0] < lo_span:
            continue
        if times[-1] - times[k] < hi_span:
            continue
        pre_mean = pref[k] / k
        post_mean = (total - pref[k]) / (n - k)
        diff = post_mean - pre_mean
        if direction == 1 and diff <= 0:
            continue
        if direction == -1 and diff >= 0:
            continue
        score = abs(diff) * math.sqrt(k * (n - k) / n) / sigma0
        if best is None or score > best[0]:
            best = (score, k, diff)
    return best


def _segment_median(logs, a, b):
    if b <= a:
        return None
    return _median(logs[a:b])


def _walk_back(times, logs, split, thresh):
    """Walk back from a split while the smoothed log stays above thresh.

    Returns (onset, first_elevated_index): the onset is the midpoint
    between the last baseline-consistent reading and the first
    elevated one.
    """
    n = len(logs)
    smooth = []
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        smooth.append(_median(logs[lo:hi]))
    j = split
    while j > 0 and smooth[j - 1] > thresh:
        j -= 1
    if j >= n:
        j = n - 1
    if j == 0:
        return times[0], 0
    return 0.5 * (times[j - 1] + times[j]), j


def _spike_onset(times, logs, split, dk, base_log, sigma0):
    """Onset of a spike: the first reading where the smoothed level
    rises above the high threshold, scanning forward from the split.
    The split can land before the spike (the pre/post means differ
    even then), so walking back from it would report the split time,
    not the spike's start. Returns None when the split itself is
    already elevated or no such reading is found inside the spike.
    """
    n = len(logs)
    hi = base_log + max(0.15, 2.0 * sigma0)
    sm = [_median(logs[max(0, i - 1):min(n, i + 2)]) for i in range(n)]
    if sm[split] > hi:
        return None
    for i in range(split + 1, split + dk):
        if sm[i] > hi:
            return 0.5 * (times[i - 1] + times[i])
    return None


def _onset_estimate(times, logs, split, base_log, sigma0, sigma_base,
                    step_log=None):
    """Onset as the midpoint of the bracket around the first departure.

    Two walk-backs: a high threshold (above baseline wander) gives a
    late but safe bracket for abrupt changes, a low threshold (just
    above baseline noise) catches a slow rise early. When they
    disagree, the smoothed jump across the high bracket decides: a
    jump that is a large share of the whole step means an abrupt
    change (trust the high bracket); a small share means a gradual
    rise (trust the low bracket).
    """
    t_hi, j_hi = _walk_back(
        times, logs, split, base_log + max(0.15, 2.0 * sigma0))
    t_lo, j_lo = _walk_back(
        times, logs, split, base_log + max(0.04, 0.6 * sigma_base))
    if t_lo >= t_hi - 0.5:
        return t_hi
    if j_hi > 0:
        n = len(logs)
        s_hi = _median(logs[max(0, j_hi - 1):min(n, j_hi + 2)])
        s_lo = _median(logs[max(0, j_hi - 2):min(n, j_hi + 1)])
        jump = s_hi - s_lo
        abrupt = jump > max(0.08, 1.5 * sigma0)
        if step_log is not None and step_log > 0:
            abrupt = abrupt and jump > 0.4 * step_log
        if abrupt:
            return t_hi
    return t_lo


def _quad_vertex(times, logs, a, b):
    """Vertex of the least-squares quadratic fit over logs[a:b].

    Returns (vertex_time, vertex_value) or None when the fit is not
    convex. For an accelerating rise the vertex is where the curve
    leaves the baseline, i.e. the onset.
    """
    n = b - a
    if n < 6:
        return None
    t0 = times[a]
    us = [times[i] - t0 for i in range(a, b)]
    ys = logs[a:b]
    s0 = float(n)
    s1 = sum(us)
    s2 = sum(u * u for u in us)
    s3 = sum(u ** 3 for u in us)
    s4 = sum(u ** 4 for u in us)
    t_0 = sum(ys)
    t_1 = sum(u * y for u, y in zip(us, ys))
    t_2 = sum(u * u * y for u, y in zip(us, ys))
    mat = [[s0, s1, s2, t_0], [s1, s2, s3, t_1], [s2, s3, s4, t_2]]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        if abs(mat[col][col]) < 1e-12:
            return None
        for r in range(col + 1, 3):
            f = mat[r][col] / mat[col][col]
            for cc in range(col, 4):
                mat[r][cc] -= f * mat[col][cc]
    coef = [0.0] * 3
    for r in range(2, -1, -1):
        coef[r] = (
            mat[r][3] - sum(mat[r][cc] * coef[cc] for cc in range(r + 1, 3))
        ) / mat[r][r]
    qa, qb, qc = coef
    if qc <= 1e-7:
        return None
    u_v = -qb / (2.0 * qc)
    v = t0 + u_v
    val = qa + qb * u_v + qc * u_v * u_v
    return v, val


def _has_level_run(times, logs, a, b, level, base, tol=0.30, min_run=3):
    """True when a run of >= min_run smoothed readings sits at `level`
    in logs[a:b] (a recurring operating level, not a one-off). A
    reading counts only when it is near the level AND most of the way
    up from `base` toward it, so a partial recovery is never mistaken
    for a return to the peak level."""
    if b - a < min_run:
        return False
    floor = base + 0.6 * (level - base)
    smooth = []
    for i in range(a, b):
        lo = max(a, i - 1)
        hi = min(b, i + 2)
        smooth.append(_median(logs[lo:hi]))
    run = 0
    for v in smooth:
        if abs(v - level) < tol and v > floor:
            run += 1
            if run >= min_run:
                return True
        else:
            run = 0
    return False


def _ols_slope(times, logs, a, b):
    """Ordinary-least-squares slope of logs on times over [a, b)."""
    n = b - a
    if n < 3:
        return 0.0
    mt = sum(times[a:b]) / n
    my = sum(logs[a:b]) / n
    num = sum((times[i] - mt) * (logs[i] - my) for i in range(a, b))
    den = sum((times[i] - mt) ** 2 for i in range(a, b))
    if den <= 0:
        return 0.0
    return num / den


def _thirds_medians(times, logs, start):
    """Log-medians of the first/middle/last third (by time) of a segment."""
    n = len(logs)
    if n - start < 3:
        return None
    t0 = times[start]
    t1 = times[-1]
    span = t1 - t0
    if span <= 0:
        return None
    cuts = (t0 + span / 3.0, t0 + 2.0 * span / 3.0)
    parts = [[], [], []]
    for i in range(start, n):
        if times[i] < cuts[0]:
            parts[0].append(logs[i])
        elif times[i] < cuts[1]:
            parts[1].append(logs[i])
        else:
            parts[2].append(logs[i])
    if any(not p for p in parts):
        return None
    return tuple(_median(p) for p in parts)


def _tail_median(logs, count):
    return _median(logs[-count:])


def classify(times, values):
    """Return (label, onset_time or None)."""
    n = len(times)
    if n < 4:
        return "insufficient_data", None
    logs = [math.log(v) for v in values]

    # --- floor / inactive readings ---
    active = detect_floor(times, logs)
    act_idx = [i for i in range(n) if active[i]]
    if not act_idx:
        return "insufficient_data", None
    # Rules A and B use the full active timestamps (glitches included).
    if len(act_idx) < 15:
        return "insufficient_data", None
    if times[act_idx[-1]] - times[act_idx[0]] < 14.0:
        return "insufficient_data", None

    # --- glitches (kept for counts, dropped for shape) ---
    glitch = detect_glitches(times, logs, active)
    clean = [i for i in act_idx if not glitch[i]]
    if len(clean) < 10:
        return "insufficient_data", None
    ct = [times[i] for i in clean]
    cy = [logs[i] for i in clean]
    m = len(cy)

    centre = _median(cy)
    sigma = _mad_sigma(cy, centre)
    if sigma <= 0.0:
        sigma = 0.05
    sigma0 = _noise_sigma_from_diffs(cy)
    # Baseline noise scale from the first quarter of the series.
    q = max(6, m // 4)
    q_med = _median(cy[:q])
    sigma_base = _mad_sigma(cy[:q], q_med)
    if sigma_base <= 0.0:
        sigma_base = 0.03

    # --- strongest upward change ---
    up = best_split(ct, cy, sigma0, direction=1)
    up_ok = False
    up_weak = False
    up_k = up_diff = None
    if up is not None:
        score, k, diff = up
        pre_med = _segment_median(cy, 0, k)
        post_med = _segment_median(cy, k, m)
        # Peak elevation in the post segment (median of the best
        # 5-reading window): a spike lifts only part of the post
        # segment, so its post median stays close to baseline while
        # its peak is far above it.
        peak_med = None
        for a in range(k, m - 4):
            wm = _median(cy[a:a + 5])
            if peak_med is None or wm > peak_med:
                peak_med = wm
        if pre_med is not None and post_med is not None and peak_med is not None:
            strong_mean = (
                score >= MIN_T_SCORE
                and diff > MIN_CHANGE_LOG
                and (
                    post_med - pre_med > MIN_CHANGE_LOG
                    or peak_med - pre_med > max(MIN_CHANGE_LOG, 3.0 * sigma0)
                )
            )
            # A short spike dilutes the post mean, so its score and
            # mean difference stay small while its peak is clear.
            spike_like = (
                score >= 2.0
                and diff > 0.05
                and peak_med - pre_med > max(0.30, 3.5 * sigma0)
            )
            if strong_mean:
                up_ok = True
                up_k, up_diff = k, diff
            elif spike_like:
                up_ok = True
                up_weak = True
                up_k, up_diff = k, diff

    if up_ok:
        k = up_k
        base = _segment_median(cy, 0, k)
        # Refine the baseline: the pre-split median can be dragged up
        # when the split lands mid-rise. Walk back to the first
        # departure with the low threshold and take the median of the
        # readings before it (baseline-consistent by construction).
        _, j_lo0 = _walk_back(
            ct, cy, k, base + max(0.04, 0.6 * sigma_base))
        if 6 <= j_lo0:
            base = _median(cy[:j_lo0])
        # --- recovery after the rise? (spike) ---
        post_n = m - k
        spike = False
        if post_n >= 9:
            down = best_split(
                ct[k:], cy[k:], sigma0, lo_count=4, hi_count=5,
                lo_span=2.0, hi_span=5.0, direction=-1,
            )
            if down is not None:
                dscore, dk, ddiff = down
                # The spike's peak level is the strongest short
                # window inside the elevated segment, not its
                # median: the split can start before the spike,
                # which would dilute the segment median toward
                # baseline and hide the recovery.
                if dk >= 5:
                    peak_seg = max(
                        _median(cy[a:a + 5])
                        for a in range(k, k + dk - 4)
                    )
                else:
                    peak_seg = _segment_median(cy, k, k + dk)
                end_med = _segment_median(cy, k + dk, m)
                if (
                    peak_seg is not None
                    and end_med is not None
                    and dscore >= MIN_T_SCORE
                    and -ddiff > MIN_CHANGE_LOG
                    and peak_seg - base > MIN_CHANGE_LOG
                    and (end_med - base) < RECOVERY_RATIO * (peak_seg - base)
                    and ct[k + dk - 1] - ct[k] >= SPIKE_MIN_DAYS
                    and dk >= SPIKE_MIN_READINGS
                ):
                    spike = True
        if spike:
            # A genuine spike happens once. If the same level recurs
            # after the recovery, or already recurred before the
            # spike, it is a recurring operating level, not a spike.
            if _has_level_run(ct, cy, k + dk, m, peak_seg, base):
                return "no_change", None
            if _has_level_run(ct, cy, 0, k, peak_seg, base):
                return "no_change", None
            onset = _spike_onset(ct, cy, k, dk, base, sigma0)
            if onset is None:
                onset = _onset_estimate(
                    ct, cy, k, base, sigma0, sigma_base, peak_seg - base)
            return "spike_recovery", onset
        # --- recurring operating level: the old level reappears
        # in a run of consecutive post-change readings (after the
        # initial departure), so the series alternates between
        # levels rather than moving to a new one. A genuine step
        # or rise leaves almost no post-change reading near the
        # old level; a near-base run starting at the split itself
        # is just the rise's early part and is ignored.
        post_med = _segment_median(cy, k, m)
        if post_med is not None:
            step_log = post_med - base
            if step_log > MIN_CHANGE_LOG:
                tol = max(0.06, 0.25 * step_log)
                run = 0
                run_start = None
                recur = False
                for i in range(k, m):
                    if abs(cy[i] - base) < tol:
                        if run == 0:
                            run_start = i
                        run += 1
                        if (
                            run >= 2
                            and run_start > k
                            and ct[i] - ct[run_start] >= 0.2
                        ):
                            recur = True
                            break
                    else:
                        run = 0
                if recur:
                    return "no_change", None
        if up_weak:
            # A weak mean change with a strong peak but no recovery
            # is a transient or noise, not a confirmed change.
            pass
        else:
            # --- rule C: the elevation is only the last 2-5 readings ---
            thresh_hi = base + max(0.15, 2.0 * sigma0)
            smooth = []
            for i in range(m):
                lo = max(0, i - 1)
                hi = min(m, i + 2)
                smooth.append(_median(cy[lo:hi]))
            last_base = None
            for i in range(m):
                if smooth[i] <= thresh_hi:
                    last_base = i
            if last_base is not None:
                tail_n = m - 1 - last_base
                if 2 <= tail_n <= 5:
                    # The departure must start from the baseline:
                    # the readings just before the tail must sit at
                    # the baseline level. A single noise dip inside
                    # a long rise leaves the preceding readings far
                    # above baseline, so it is not a departure that
                    # exists only at the very end.
                    pre_tail = cy[max(0, last_base - 4):last_base + 1]
                    if _median(pre_tail) > base + max(0.10, 1.5 * sigma0):
                        pass
                    else:
                        mid = 0.5 * (ct[last_base] + ct[last_base + 1])
                        if ct[-1] - mid < 7.0:
                            # A return to an earlier high regime is not
                            # a new change (and does not trigger rule C).
                            tail_level = _median(cy[last_base + 1:])
                            pre_tail_med = _median(cy[:last_base + 1])
                            if _has_level_run(ct, cy, 0, last_base + 1, tail_level, pre_tail_med):
                                return "no_change", None
                            return "insufficient_data", None
            # --- rise vs step: does the level keep climbing late? ---
            # Measure from the first departure (the gap-tolerant
            # walk-back index), not from the split: for a gradual
            # rise the split lands mid-rise, so a segment starting
            # at the split sees only the flat tail and looks like
            # a step.
            t_lo, j_lo = _walk_back(
                ct, cy, k, base + max(0.04, 0.6 * sigma_base))
            seg = max(j_lo, 0)
            thirds = _thirds_medians(ct, cy, seg)
            late_rise = False
            monotone_rise = False
            if thirds is not None:
                m1, m2, m3 = thirds
                late_rise = m3 - m2 > 0.05
                monotone_rise = m3 > m2 > m1 and m3 - m1 > 0.20
            # Fit a line to the last two thirds of the post segment:
            # a step's plateau has ~zero slope there, a rise does not.
            t0 = ct[seg]
            t1 = ct[-1]
            fit_from = seg
            while fit_from < m and ct[fit_from] < t0 + (t1 - t0) / 3.0:
                fit_from += 1
            slope = _ols_slope(ct, cy, fit_from, m)
            fit_span = t1 - ct[fit_from] if fit_from < m else 0.0
            step_log = _segment_median(cy, k, m) - base
            if (
                (slope * fit_span > max(0.15, 3.0 * sigma0) and late_rise)
                or monotone_rise
                or slope * fit_span > max(0.30, 4.0 * sigma0)
            ):
                # For a gradual rise the threshold walk-back lands
                # late, so refine the onset with the vertex of a
                # quadratic fitted over the rise (anchored 15 days
                # before the first departure): for an accelerating
                # rise the vertex is where the curve leaves baseline.
                # Accept it only when its value sits at the baseline
                # and it is close to the walk-back onset: a vertex
                # far earlier is a two-stage artefact, not the onset.
                a = j_lo
                while a > 0 and ct[a - 1] >= t_lo - 15.0:
                    a -= 1
                vertex = _quad_vertex(ct, cy, a, m)
                if vertex is not None:
                    v_time, v_val = vertex
                    if (
                        abs(v_val - base) <= 0.12
                        and t_lo - 12.0 <= v_time <= t_lo
                    ):
                        return "sustained_rise", v_time
                onset = _onset_estimate(
                    ct, cy, k, base, sigma0, sigma_base, step_log)
                return "sustained_rise", onset
            onset = _onset_estimate(
                ct, cy, k, base, sigma0, sigma_base, step_log)
            return "step_stable", onset

    # --- no upward change: a downward split may hide a spike whose ---
    # --- onset sits before the recovery. ---
    down = best_split(ct, cy, sigma0, direction=-1)
    if down is not None:
        dscore, dk, ddiff = down
        pre_med = _segment_median(cy, 0, dk)
        post_med = _segment_median(cy, dk, m)
        if (
            dscore >= MIN_T_SCORE
            and -ddiff > MIN_CHANGE_LOG
            and pre_med is not None
            and post_med is not None
            and pre_med - post_med > MIN_CHANGE_LOG
        ):
            # Look for the upward onset inside the pre segment.
            inner = best_split(
                ct[:dk], cy[:dk], sigma0, lo_count=4, hi_count=4,
                lo_span=5.0, hi_span=3.0, direction=1,
            )
            if inner is not None:
                iscore, ik, idiff = inner
                base2 = _segment_median(cy, 0, ik)
                peak2 = _segment_median(cy, ik, dk)
                if (
                    iscore >= MIN_T_SCORE
                    and idiff > MIN_CHANGE_LOG
                    and base2 is not None
                    and peak2 is not None
                    and peak2 - base2 > MIN_CHANGE_LOG
                    and abs(post_med - base2)
                    < RECOVERY_RATIO * (peak2 - base2)
                    and ct[dk - 1] - ct[ik] >= SPIKE_MIN_DAYS
                    and dk - ik >= SPIKE_MIN_READINGS
                ):
                    onset = _spike_onset(
                        ct, cy, ik, dk - ik, base2, sigma0)
                    if onset is None:
                        onset = _onset_estimate(
                            ct, cy, ik, base2, sigma0, sigma_base,
                            peak2 - base2)
                    return "spike_recovery", onset

    # --- rule C: a clear upward departure only at the very end ---
    base_all = _median(cy[: max(6, m // 2)])
    for tail_k in (2, 3, 4, 5):
        if m - tail_k < 6:
            continue
        tail = cy[m - tail_k:]
        tail_med = _median(tail)
        pre_tail_med = _median(cy[: m - tail_k])
        if tail_med - pre_tail_med <= max(MIN_CHANGE_LOG, 3.0 * sigma):
            continue
        # A decaying tail (last reading back near baseline) is a
        # restart transient, not a departure.
        if cy[-1] - pre_tail_med < 0.5 * (tail_med - pre_tail_med):
            continue
        # A return to an earlier high regime does not trigger C.
        earlier_high = False
        for a in range(0, m - tail_k - 4):
            if abs(_median(cy[a:a + 5]) - tail_med) < 0.5 * sigma + 0.05:
                earlier_high = True
                break
        if earlier_high:
            continue
        first_tail_t = ct[m - tail_k]
        last_pre_t = ct[m - tail_k - 1]
        mid = 0.5 * (last_pre_t + first_tail_t)
        if ct[-1] - mid < 7.0:
            return "insufficient_data", None
        break

    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    times = data["timestamps"]
    values = data["values"]
    label, onset = classify(times, values)
    if onset is not None:
        onset = round(float(onset), 4)
        onset = min(max(onset, float(times[0])), float(times[-1]))
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, separators=(",", ":")) + "\n")


def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[: -len(".in")]
        process_file(
            os.path.join(in_dir, name),
            os.path.join(out_dir, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
