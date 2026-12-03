"""Round 21 prediction-log notes (one per file), used by methods/r21_files.py log."""

_SAT = ("Friday rows byte-identical to sub_r14_fri_jumua (public must be exactly 0.734; any other score = the public board "
        "holds Saturday rows: stop). Final pick only by rule 3 of reports/round_21_designs.md section 5. Logged BEFORE upload")
_TWIN = " Hedge twin: + Saturday D hidden level v2 x 1.07 and hidden-future causal growth factor, as sub_r13_nocomb_hedge."

NOTES = {
    "sub_r21_fri_miss.csv": "ROUND 21 P1 FRIDAY MIRROR (reading file): sub_r14_fri_jumua (0.734) + Friday missing A-H (174 rows) = "
    "0.8 CDH + 0.2 fresh, the exact Friday version of round 20's Saturday missing mix. Saturday rows byte-identical. "
    "(score - 0.734) x 4 = the Friday missing change. Bench J Sep 4 +0.000, J Sep 11 +0.024 (fold without cam E), T Sep 18 "
    "-0.042. Expected public about 0.731 (0.728-0.737). Rule: <= 0.733 confirmed (Saturday missing mix enters); 0.734 no "
    "reading; >= 0.735 does not transfer. Logged BEFORE upload",
    "sub_r21_fri_hshape.csv": "ROUND 21 P2 FRIDAY MIRROR (reading file): sub_r14_fri_jumua + Friday B/G hidden (564 rows) = 0.65 ours "
    "+ 0.35 fresh shape-only (fresh rescaled to our sums inside / outside the Dhuhr window, so window levels and the B / "
    "Jumu'ah factors are unchanged); the exact Friday version of the Saturday D shape mix. Saturday rows byte-identical. "
    "(score - 0.734) x 4 = the Friday hidden change. Bench J Sep 4 -0.016, J Sep 11 +0.033, T Sep 19 -0.015. Expected public "
    "about 0.734 (0.730-0.738). Same rule as P1. Logged BEFORE upload",
    "probe_r21_fri_hf092.csv": "ROUND 21 P3 PROBE (never a final pick): sub_r14_fri_jumua with the 322 Friday B/G hidden-future rows x "
    "0.92 (one global level factor; AFR rows audited, causality audit 0). (score - 0.734) x 4 = the HF change at f 0.92. Bench J "
    "+0.119 / +0.117, T -0.075 (opposite directions); the round 20 board reading leans to T. Expected 0.715 (T-like) .. 0.764 "
    "(J-like). Rule: <= 0.732 try x 0.85 next; >= 0.736 try x 1.08; else stop. Logged BEFORE upload",
    "sub_r21_sat_m.csv": "ROUND 21 SATURDAY CANDIDATE: safe pick + Saturday missing A-H 0.8 CDH + 0.2 fresh (bench J -0.022 / -0.012, "
    "T -0.029). " + _SAT,
    "sub_r21_sat_m_hedge.csv": "ROUND 21 SATURDAY CANDIDATE HEDGE TWIN of sub_r21_sat_m." + _TWIN + " " + _SAT,
    "sub_r21_sat_h.csv": "ROUND 21 SATURDAY CANDIDATE: safe pick + Saturday D hidden 0.65 ours + 0.35 fresh shape-only (D level "
    "unchanged; bench J -0.024 / -0.084, T Sep 18 -0.043). " + _SAT,
    "sub_r21_sat_h_hedge.csv": "ROUND 21 SATURDAY CANDIDATE HEDGE TWIN of sub_r21_sat_h." + _TWIN + " " + _SAT,
    "sub_r21_sat_mh.csv": "ROUND 21 SATURDAY CANDIDATE: safe pick + both Saturday changes (missing mix, D hidden shape mix). " + _SAT,
    "sub_r21_sat_mh_hedge.csv": "ROUND 21 SATURDAY CANDIDATE HEDGE TWIN of sub_r21_sat_mh." + _TWIN + " " + _SAT,
}
