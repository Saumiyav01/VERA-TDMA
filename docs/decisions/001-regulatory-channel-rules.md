# 001: Regulatory channel rules

- **Status:** accepted, 2026-12-16
- **Applies to:** `allowed_options` in `src/vera_tdma/rrm/channels.py`, and the
  independent re-check in `verify/rrm_verifier.py` (T2.5)

Both rules take the stricter reading. A lost option costs some capacity; a wrong
option breaks FCC rules.

## DFS non-occupancy removes the whole block

After radar is seen on a 5 GHz channel, every bonding block containing that
channel is excluded while `now < until` (at least 30 minutes, 47 CFR
15.407(h)(2)(iv)). The block is available again exactly at `until`.

Static puncturing does not rescue a block: one that punctures the radar channel
is excluded too.

**Cost:** a radar hit on one channel can remove a 160 MHz block that puncturing
would have kept at 140 MHz.

## One AFC grant must cover the whole 6 GHz standard-power block

A standard-power option needs a single `AfcGrant` that

- has not expired (`now < expires_at`),
- covers every 20 MHz channel of the block, punctured ones included, and
- allows the radio's power (`eirp_qdbm <= grant.max_eirp_qdbm`).

Grants are never combined. Standard power also stays within U-NII-5 and U-NII-7,
whatever a grant says.

**Cost:** two adjacent grants do not open the wider block that spans them.

## Not covered yet

`allowed_options` does not check EIRP or power density limits for 2.4 GHz, 5 GHz
or 6 GHz low-power indoor (LPI) operation. `verify/rrm_verifier.py` will audit
them in T2.5, before any plan can be published.
