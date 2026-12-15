"""Round-playing kernel of the Monte-Carlo simulator.

This module is loaded *twice* by :mod:`bjradar.sim.engine`: once as plain Python
(the reference / fallback implementation) and once with every function wrapped
in ``numba.njit`` (when numba is installed). The source is identical, so both
paths produce identical results for identical inputs; shuffles are generated
outside the kernel (NumPy ``Generator``) and passed in as card arrays.

Card dealing order for one round (``n`` = 1 + other players, our seat first)::

    first card to each seat, dealer upcard, second card to each seat,
    dealer hole card (PEEK games only), then each seat plays its hands in
    order (draws taken from the shoe in order), then the dealer: in ENHC games
    the dealer's second card is drawn now, then the dealer draws to 17.

All quantities in the kernel are in units of our *initial* bet (the driver
multiplies by the bet size). Our seat's TC-dependent decisions (insurance,
index plays) use the running count of every card seen so far and the number
of cards physically removed from the shoe (including the unseen burn and hole
cards), i.e. the same semantics as :class:`bjradar.core.shoe.ShoeTracker`.
"""

from __future__ import annotations

import math

import numpy as np

_USE_NUMBA = globals().get("_USE_NUMBA", False)

if _USE_NUMBA:  # pragma: no cover - exercised when numba is installed
    import numba

    jit = numba.njit(cache=True, nogil=True)
else:

    def jit(fn):
        return fn


# ---------------------------------------------------------------- parameter vector
P_DECKS = 0
P_H17 = 1
P_BJPAY = 2
P_DAS = 3
P_MAXSPLIT = 4
P_RSA = 5
P_HSA = 6
P_SURR = 7  # 0 none, 1 late, 2 early
P_HOLE = 8  # 0 peek, 1 enhc (lose all), 2 enhc_obo
P_INS_OFFERED = 9
P_DBL = 10  # 0 any two, 1 9-11, 2 10-11
P_USE_DEV = 11
P_INS_TC = 12  # >= 1e8 disables insurance
P_WONG = 13  # <= -1e8 disables wonging out
P_OTHERS = 14
P_CUT = 15
P_INFINITE = 16
P_IRC = 17
P_FDS = 18  # full-deck tag sum (unbalanced systems)
P_BALANCED = 19
P_MINU = 20
P_MAXU = 21
P_ROUND = 22  # 0 exact, 1 truncate, 2 floor, 3 nearest, 4 half
P_NCARDS = 23
P_CURVE_EVERY = 24
N_PARAMS = 25

# ---------------------------------------------------------------- accumulators
A_ROUNDS = 0
A_NET = 1
A_NET2 = 2
A_INIT = 3  # sum of initial bets (units)
A_ACTION = 4  # sum of all money wagered incl. doubles / splits / insurance
A_HANDS = 5  # our hands played with a bet (incl. split hands)
A_BET_ROUNDS = 6
A_CUM = 7
A_PEAK = 8
A_MAXDD = 9
A_MAXPRE = 10
A_MINPRE = 11
A_SHOES = 12  # completed shoes
A_SHOE_NET = 13  # running net of the current shoe
A_SHOE_MIN = 14  # running min prefix of the current shoe
A_INS = 15  # insurance bets taken
A_IN_SHOE = 16  # 1 while a shoe is partially played (the driver discards it)
N_ACC = 17

TC_BINS = 21  # floor(TC) clipped to -10..+10
TC_OFFSET = 10
#: tc_stats columns: rounds, sum unit result, sum unit result^2, net, bet, sum of exact TC
TC_COLS = 6
RAMP_OFFSET = 20  # ramp array index = clip(key, -20, 20) + 20

# action codes (must match bjradar.sim.strategy.ACTION_CODE)
ACT_H = 0
ACT_S = 1
ACT_D = 2
ACT_P = 3
ACT_R = 4

SOFT_BASE = 22
PAIR_BASE = 44
MAX_HANDS = 8

# deviation table columns: kind (0 hard play, 1 hard surrender, 2 pair split), value, up, index, above, below
DEV_KIND = 0
DEV_VAL = 1
DEV_UP = 2
DEV_IDX = 3
DEV_ABOVE = 4
DEV_BELOW = 5

# hand states
HS_LIVE = 0
HS_BUST = 1
HS_SURR = 2

# out array (per round diagnostics for single-round runs)
O_NHANDS = 0
O_DEALER_TOTAL = 1  # 22 = bust, 0 = not played
O_DEALER_BJ = 2
O_PLAYER_BJ = 3
O_INSURANCE = 4
O_EARLY_SURR = 5
O_HAND0 = 6  # then per hand: total, bet, state, ncards
O_SIZE = O_HAND0 + 4 * MAX_HANDS


@jit
def best_total(hard, ace):
    if ace and hard + 10 <= 21:
        return hard + 10
    return hard


@jit
def is_soft(hard, ace):
    return ace and hard + 10 <= 21


@jit
def true_count(rc, pos, params):
    """Balanced-equivalent true count with KO-style conversion for unbalanced systems."""
    if params[P_INFINITE] > 0.5:
        return 0.0
    remaining = params[P_NCARDS] - pos
    decks_rem = remaining / 52.0
    if decks_rem < 0.25:
        decks_rem = 0.25
    adj = rc
    if params[P_BALANCED] < 0.5:
        dealt = params[P_DECKS] - decks_rem
        if dealt < 0.0:
            dealt = 0.0
        adj = rc - params[P_IRC] - params[P_FDS] * dealt
    return adj / decks_rem


@jit
def rounded_tc(tc, mode):
    if mode == 1:
        return float(math.trunc(tc))
    if mode == 2:
        return math.floor(tc)
    if mode == 3:
        return math.copysign(math.floor(abs(tc) + 0.5), tc)
    if mode == 4:
        return math.copysign(math.floor(abs(tc) * 2.0 + 0.5) / 2.0, tc)
    return tc


@jit
def double_allowed(rule, hard, ace):
    if rule == 0:
        return True
    if is_soft(hard, ace):
        return False
    if rule == 1:
        return hard >= 9 and hard <= 11
    return hard >= 10 and hard <= 11


@jit
def choose_action(rank, htype, up, can_d, can_p, can_r, tc, use_dev, devs, hard, pair_card, soft):
    """Best permitted action from the ranking table, with optional Hi-Lo index plays."""
    skip_r = False
    if use_dev:
        nd = devs.shape[0]
        # surrender index plays (two-card hard hands only)
        if can_r and not soft and pair_card == 0:
            for i in range(nd):
                if devs[i, DEV_KIND] == 1.0 and devs[i, DEV_VAL] == hard and devs[i, DEV_UP] == up:
                    if tc >= devs[i, DEV_IDX]:
                        return ACT_R
                    skip_r = True
        # pair split index plays (e.g. T,T vs 5/6)
        if can_p and pair_card > 0:
            for i in range(nd):
                if devs[i, DEV_KIND] == 2.0 and devs[i, DEV_VAL] == pair_card and devs[i, DEV_UP] == up:
                    if tc >= devs[i, DEV_IDX]:
                        return ACT_P
    basic = ACT_S
    for j in range(5):
        a = int(rank[htype, up, j])
        if a < 0:
            break
        if a == ACT_D and not can_d:
            continue
        if a == ACT_P and not can_p:
            continue
        if a == ACT_R and (not can_r or skip_r):
            continue
        basic = a
        break
    if use_dev and not soft and (basic == ACT_H or basic == ACT_S or basic == ACT_D):
        nd = devs.shape[0]
        for i in range(nd):
            if devs[i, DEV_KIND] == 0.0 and devs[i, DEV_VAL] == hard and devs[i, DEV_UP] == up:
                want = devs[i, DEV_ABOVE] if tc >= devs[i, DEV_IDX] else devs[i, DEV_BELOW]
                w = int(want)
                if w == ACT_D and not can_d:
                    w = ACT_H
                return w
    return basic


# work-array rows (int64 ``ws``)
W_C1 = 0
W_C2 = 1
W_HARD = 2
W_N = 3
W_STATE = 4
W_HC1 = 5
W_HC2 = 6
W_ACE = 7
W_SA = 8
W_OHARD = 9
W_OACE = 10
W_OSTATE = 11
W_ONC = 12
W_EARLY = 13
N_WS = 14
# float64 ``wf`` rows
F_BET = 0
F_OBET = 1
N_WF = 2


@jit
def draw(shoe, pos, st, tags, visible):
    """Take the next card. ``st[1]`` counts wrap-arounds (running out of cards)."""
    if pos >= shoe.shape[0]:
        pos = 0
        st[1] += 1.0
    c = int(shoe[pos])
    if visible:
        st[0] += tags[c]
    return c, pos + 1


@jit
def _new_split_hand(ws, wf, j, c):
    ws[W_HARD, j] = c
    ws[W_ACE, j] = 1 if c == 1 else 0
    ws[W_N, j] = 1
    wf[F_BET, j] = 1.0
    ws[W_STATE, j] = HS_LIVE
    ws[W_HC1, j] = c
    ws[W_HC2, j] = 0
    ws[W_SA, j] = 1 if c == 1 else 0


@jit
def _second_card(shoe, pos, st, tags, ws, wf, i, n_hands, max_split, rsa):
    """Deal the second card to split hand ``i`` (resplitting aces when allowed)."""
    while ws[W_N, i] == 1:
        x, pos = draw(shoe, pos, st, tags, True)
        ws[W_HARD, i] += x
        if x == 1:
            ws[W_ACE, i] = 1
        ws[W_N, i] = 2
        ws[W_HC2, i] = x
        if ws[W_SA, i] == 1 and x == 1 and rsa and n_hands < max_split:
            _new_split_hand(ws, wf, n_hands, 1)
            n_hands += 1
            ws[W_HARD, i] = 1
            ws[W_N, i] = 1
            ws[W_HC2, i] = 0
    return pos, n_hands


@jit
def play_seat(shoe, pos, st, c1, c2, up, params, rank, devs, tags, use_dev, ws, wf):
    """Play every hand of one seat (after the initial deal). Returns (pos, n_hands).

    Hand state is left in the ``ws``/``wf`` work rows. ``st[0]`` is the running
    count; drawn cards are counted immediately.
    """
    max_split = int(params[P_MAXSPLIT])
    if max_split > MAX_HANDS:
        max_split = MAX_HANDS
    das = params[P_DAS] > 0.5
    rsa = params[P_RSA] > 0.5
    hsa = params[P_HSA] > 0.5
    dbl_rule = int(params[P_DBL])
    late_surr = int(params[P_SURR]) == 1
    n_hands = 1
    ws[W_HARD, 0] = c1 + c2
    ws[W_ACE, 0] = 1 if (c1 == 1 or c2 == 1) else 0
    ws[W_N, 0] = 2
    wf[F_BET, 0] = 1.0
    ws[W_STATE, 0] = HS_LIVE
    ws[W_HC1, 0] = c1
    ws[W_HC2, 0] = c2
    ws[W_SA, 0] = 0
    i = 0
    while i < n_hands:
        if ws[W_N, i] == 1:
            pos, n_hands = _second_card(shoe, pos, st, tags, ws, wf, i, n_hands, max_split, rsa)
        if ws[W_SA, i] == 1 and not hsa:
            i += 1
            continue  # split aces receive exactly one card
        while True:
            hard = ws[W_HARD, i]
            ace = ws[W_ACE, i] == 1
            total = best_total(hard, ace)
            if hard > 21:
                ws[W_STATE, i] = HS_BUST
                break
            if total >= 21:
                break
            two = ws[W_N, i] == 2
            soft = is_soft(hard, ace)
            can_d = two and double_allowed(dbl_rule, hard, ace) and (n_hands == 1 or das) and ws[W_SA, i] == 0
            pair_card = 0
            can_p = False
            if two and ws[W_HC1, i] == ws[W_HC2, i]:
                pc = ws[W_HC1, i]
                can_p = n_hands < max_split and (pc != 1 or n_hands == 1 or rsa)
                if can_p:
                    pair_card = pc
            can_r = two and n_hands == 1 and late_surr
            if can_p:
                htype = PAIR_BASE + (n_hands - 1) * 10 + (pair_card - 1)
            elif soft:
                htype = SOFT_BASE + total
            else:
                htype = total
            tc = 0.0
            if use_dev:
                tc = true_count(st[0], pos, params)
            a = choose_action(rank, htype, up, can_d, can_p, can_r, tc, use_dev, devs, total, pair_card, soft)
            if a == ACT_S:
                break
            if a == ACT_R:
                ws[W_STATE, i] = HS_SURR
                break
            if a == ACT_P:
                c = ws[W_HC1, i]
                _new_split_hand(ws, wf, n_hands, c)
                n_hands += 1
                _new_split_hand(ws, wf, i, c)
                pos, n_hands = _second_card(shoe, pos, st, tags, ws, wf, i, n_hands, max_split, rsa)
                if ws[W_SA, i] == 1 and not hsa:
                    break
                continue
            # hit or double: one card
            x, pos = draw(shoe, pos, st, tags, True)
            ws[W_HARD, i] += x
            if x == 1:
                ws[W_ACE, i] = 1
            ws[W_N, i] += 1
            if a == ACT_D:
                wf[F_BET, i] = 2.0
                if ws[W_HARD, i] > 21:
                    ws[W_STATE, i] = HS_BUST
                break
        i += 1
    return pos, n_hands


@jit
def _is_bj(a1, a2):
    return (a1 == 1 and a2 == 10) or (a1 == 10 and a2 == 1)


@jit
def play_round(shoe, pos, st, params, rank, devs, tags, ws, wf, out):
    """Play one full round. Returns (pos, unit_net, unit_action, our_hands, insured)."""
    n_seats = 1 + int(params[P_OTHERS])
    hole_rule = int(params[P_HOLE])
    surr = int(params[P_SURR])
    use_dev = params[P_USE_DEV] > 0.5
    h17 = params[P_H17] > 0.5
    for k in range(O_SIZE):
        out[k] = 0.0

    # ---- initial deal
    for s in range(n_seats):
        c, pos = draw(shoe, pos, st, tags, True)
        ws[W_C1, s] = c
    up, pos = draw(shoe, pos, st, tags, True)
    for s in range(n_seats):
        c, pos = draw(shoe, pos, st, tags, True)
        ws[W_C2, s] = c
    hole = 0
    if hole_rule == 0:
        hole, pos = draw(shoe, pos, st, tags, False)

    player_bj = _is_bj(ws[W_C1, 0], ws[W_C2, 0])

    # ---- insurance (our seat only)
    ins = 0.0
    if up == 1 and params[P_INS_OFFERED] > 0.5 and params[P_INS_TC] < 1e8:
        if true_count(st[0], pos, params) >= params[P_INS_TC]:
            ins = 0.5

    # ---- early surrender (decided before the dealer checks / draws)
    for s in range(n_seats):
        ws[W_EARLY, s] = 0
        if surr != 2:
            continue
        a1 = ws[W_C1, s]
        a2 = ws[W_C2, s]
        if _is_bj(a1, a2):
            continue
        hard = a1 + a2
        ace = a1 == 1 or a2 == 1
        soft = is_soft(hard, ace)
        total = best_total(hard, ace)
        pc = 0
        if a1 == a2 and int(params[P_MAXSPLIT]) >= 2:
            htype = PAIR_BASE + (a1 - 1)
            pc = a1
        elif soft:
            htype = SOFT_BASE + total
        else:
            htype = total
        a = choose_action(rank, htype, up, double_allowed(int(params[P_DBL]), hard, ace), pc > 0, True, 0.0, False, devs, total, pc, soft)
        if a == ACT_R:
            ws[W_EARLY, s] = 1
    early0 = ws[W_EARLY, 0] == 1

    # ---- peek
    if hole_rule == 0 and (up == 1 or up == 10):
        if _is_bj(up, hole):
            st[0] += tags[hole]
            net = 0.0
            if early0:
                net = -0.5
            elif not player_bj:
                net = -1.0
            if ins > 0.0:
                net += 2.0 * ins
            out[O_DEALER_BJ] = 1.0
            out[O_DEALER_TOTAL] = 21.0
            out[O_PLAYER_BJ] = 1.0 if player_bj else 0.0
            out[O_INSURANCE] = ins
            out[O_EARLY_SURR] = 1.0 if early0 else 0.0
            out[O_NHANDS] = 1.0
            return pos, net, 1.0 + ins, 1, ins > 0.0

    # ---- players act (our seat first)
    any_live = False
    any_bj_pending = False
    our_n = 1
    for s in range(n_seats):
        a1 = ws[W_C1, s]
        a2 = ws[W_C2, s]
        if ws[W_EARLY, s] == 1 or _is_bj(a1, a2):
            if s == 0:
                ws[W_OHARD, 0] = a1 + a2
                ws[W_OACE, 0] = 1 if (a1 == 1 or a2 == 1) else 0
                wf[F_OBET, 0] = 1.0
                ws[W_OSTATE, 0] = HS_SURR if ws[W_EARLY, s] == 1 else HS_LIVE
                ws[W_ONC, 0] = 2
            if ws[W_EARLY, s] == 0 and hole_rule != 0:
                any_bj_pending = True
            continue
        pos, nh = play_seat(shoe, pos, st, a1, a2, up, params, rank, devs, tags, use_dev and s == 0, ws, wf)
        for h in range(nh):
            if ws[W_STATE, h] == HS_LIVE:
                any_live = True
            elif ws[W_STATE, h] == HS_SURR and hole_rule != 0:
                # late surrender is only honoured if the dealer has no blackjack
                any_bj_pending = True
        if s == 0:
            our_n = nh
            for h in range(nh):
                ws[W_OHARD, h] = ws[W_HARD, h]
                ws[W_OACE, h] = ws[W_ACE, h]
                wf[F_OBET, h] = wf[F_BET, h]
                ws[W_OSTATE, h] = ws[W_STATE, h]
                ws[W_ONC, h] = ws[W_N, h]

    # ---- dealer
    d_hard = up
    d_ace = up == 1
    dealer_bj = False
    dealer_played = False
    if hole_rule == 0:
        st[0] += tags[hole]  # the hole card is revealed
        d_hard += hole
        d_ace = d_ace or hole == 1
        dealer_played = True
    elif any_live or any_bj_pending or ins > 0.0:
        # (a pending insurance bet must be settled against the dealer's second card even
        # when every player hand has busted or surrendered)
        hole, pos = draw(shoe, pos, st, tags, True)
        d_hard += hole
        d_ace = d_ace or hole == 1
        dealer_played = True
        dealer_bj = _is_bj(up, hole)
    if dealer_played and any_live and not dealer_bj:
        while True:
            t = best_total(d_hard, d_ace)
            if t > 17:
                break
            if t == 17 and not (h17 and is_soft(d_hard, d_ace)):
                break
            x, pos = draw(shoe, pos, st, tags, True)
            d_hard += x
            d_ace = d_ace or x == 1
    d_total = best_total(d_hard, d_ace) if dealer_played else 0

    # ---- settle our seat (units of the initial bet)
    net = 0.0
    action = ins
    for h in range(our_n):
        action += wf[F_OBET, h]
    if dealer_bj:  # ENHC / ENHC_OBO only (peek games returned earlier)
        if early0:
            net = -0.5
        elif player_bj:
            net = 0.0
        elif hole_rule == 1:
            for h in range(our_n):
                net -= wf[F_OBET, h]
        else:
            net = -1.0
        net += 2.0 * ins
    elif early0:
        net = -0.5 - ins
    elif player_bj:
        net = params[P_BJPAY] - ins
    else:
        net = -ins
        for h in range(our_n):
            stt = ws[W_OSTATE, h]
            b = wf[F_OBET, h]
            if stt == HS_BUST:
                net -= b
            elif stt == HS_SURR:
                net -= 0.5 * b
            else:
                pt = best_total(ws[W_OHARD, h], ws[W_OACE, h] == 1)
                if d_total > 21 or pt > d_total:
                    net += b
                elif pt < d_total:
                    net -= b
    out[O_NHANDS] = our_n
    out[O_DEALER_TOTAL] = 22.0 if d_total > 21 else d_total
    out[O_DEALER_BJ] = 1.0 if dealer_bj else 0.0
    out[O_PLAYER_BJ] = 1.0 if player_bj else 0.0
    out[O_INSURANCE] = ins
    out[O_EARLY_SURR] = 1.0 if early0 else 0.0
    for h in range(our_n):
        out[O_HAND0 + 4 * h] = best_total(ws[W_OHARD, h], ws[W_OACE, h] == 1)
        out[O_HAND0 + 4 * h + 1] = wf[F_OBET, h]
        out[O_HAND0 + 4 * h + 2] = ws[W_OSTATE, h]
        out[O_HAND0 + 4 * h + 3] = ws[W_ONC, h]
    return pos, net, action, our_n, ins > 0.0


@jit
def alloc_work(n_seats):
    w = n_seats if n_seats > MAX_HANDS else MAX_HANDS
    return np.zeros((N_WS, w), dtype=np.int64), np.zeros((N_WF, w), dtype=np.float64)


@jit
def bet_for_tc(tc, params, ramp):
    """Bet in units for a true count (0 = sit out / wong out)."""
    if tc < params[P_WONG]:
        return 0.0
    key = math.floor(rounded_tc(tc, int(params[P_ROUND])))
    if key < -RAMP_OFFSET:
        key = -RAMP_OFFSET
    if key > RAMP_OFFSET:
        key = RAMP_OFFSET
    b = ramp[int(key) + RAMP_OFFSET]
    if b < params[P_MINU]:
        b = params[P_MINU]
    if b > params[P_MAXU]:
        b = params[P_MAXU]
    return b


@jit
def play_shoes(shoes, params, rank, devs, tags, ramp, acc, tc_stats, curve, curve_n, shoe_rec, rounds_target):
    """Play pre-shuffled shoes (rows) until ``rounds_target`` rounds or the rows run out.

    Returns ``(rounds_played, rows_used, shoes_completed)``. ``shoe_rec[k]``
    receives ``(net, min_prefix, rounds)`` of the k-th completed shoe in this call.
    """
    n_seats = 1 + int(params[P_OTHERS])
    ws, wf = alloc_work(n_seats)
    out = np.zeros(O_SIZE, dtype=np.float64)
    st = np.zeros(2, dtype=np.float64)
    cut = int(params[P_CUT])
    curve_every = int(params[P_CURVE_EVERY])
    played = 0
    rows = 0
    completed = 0
    nrows = shoes.shape[0]
    while played < rounds_target and rows < nrows:
        shoe = shoes[rows]
        rows += 1
        st[0] = params[P_IRC]
        pos = 1  # burn card (unseen)
        shoe_rounds = 0
        acc[A_SHOE_NET] = 0.0
        acc[A_SHOE_MIN] = 0.0
        acc[A_IN_SHOE] = 1.0
        while pos < cut and played < rounds_target:
            tc = true_count(st[0], pos, params)
            bet = bet_for_tc(tc, params, ramp)
            pos, unet, uact, nh, insured = play_round(shoe, pos, st, params, rank, devs, tags, ws, wf, out)
            net = bet * unet
            played += 1
            shoe_rounds += 1
            acc[A_ROUNDS] += 1.0
            acc[A_NET] += net
            acc[A_NET2] += net * net
            if bet > 0.0:
                acc[A_INIT] += bet
                acc[A_ACTION] += bet * uact
                acc[A_HANDS] += nh
                acc[A_BET_ROUNDS] += 1.0
                if insured:
                    acc[A_INS] += 1.0
            b = int(math.floor(tc)) + TC_OFFSET
            if b < 0:
                b = 0
            if b >= TC_BINS:
                b = TC_BINS - 1
            tc_stats[b, 0] += 1.0
            tc_stats[b, 1] += unet
            tc_stats[b, 2] += unet * unet
            tc_stats[b, 3] += net
            tc_stats[b, 4] += bet
            tc_stats[b, 5] += tc
            cum = acc[A_CUM] + net
            acc[A_CUM] = cum
            if cum > acc[A_PEAK]:
                acc[A_PEAK] = cum
            dd = acc[A_PEAK] - cum
            if dd > acc[A_MAXDD]:
                acc[A_MAXDD] = dd
            if cum > acc[A_MAXPRE]:
                acc[A_MAXPRE] = cum
            if cum < acc[A_MINPRE]:
                acc[A_MINPRE] = cum
            sn = acc[A_SHOE_NET] + net
            acc[A_SHOE_NET] = sn
            if sn < acc[A_SHOE_MIN]:
                acc[A_SHOE_MIN] = sn
            if curve_every > 0 and int(acc[A_ROUNDS]) % curve_every == 0 and curve_n[0] < curve.shape[0]:
                curve[curve_n[0]] = cum
                curve_n[0] += 1
        if pos >= cut:
            shoe_rec[completed, 0] = acc[A_SHOE_NET]
            shoe_rec[completed, 1] = acc[A_SHOE_MIN]
            shoe_rec[completed, 2] = shoe_rounds
            completed += 1
            acc[A_SHOES] += 1.0
            acc[A_IN_SHOE] = 0.0
    return played, rows, completed


@jit
def run_single_round(cards, params, rank, devs, tags, rc0, out):
    """Play one round from a fixed card sequence (testing / diagnostics).

    Returns ``(cards_used, unit_net, unit_action, our_hands, running_count_after, wraps)``;
    ``wraps > 0`` means the sequence ran out of cards.
    """
    n_seats = 1 + int(params[P_OTHERS])
    ws, wf = alloc_work(n_seats)
    st = np.zeros(2, dtype=np.float64)
    st[0] = rc0
    pos, unet, uact, nh, insured = play_round(cards, 0, st, params, rank, devs, tags, ws, wf, out)
    return pos, unet, uact, nh, st[0], st[1]
