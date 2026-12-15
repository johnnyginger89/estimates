/** The fixtures double as an executable statement of the contract invariants the UI relies on. */
import { describe, expect, it } from "vitest";
import { buildFixtures } from "./fixtures";

const fx = buildFixtures(1_765_800_000);

describe("fixture consistency", () => {
  it("is deterministic for a given clock", () => {
    expect(JSON.stringify(buildFixtures(1_765_800_000).tables)).toBe(JSON.stringify(fx.tables));
  });

  it("has consistent count arithmetic", () => {
    for (const t of fx.tables) {
      const c = t.count;
      expect(c.cards_removed + c.cards_remaining).toBe(c.initial_cards);
      expect(c.initial_cards).toBe(t.rules.decks * 52);
      if (c.composition_remaining) {
        const sum = Object.values(c.composition_remaining).reduce((a, b) => a + (b ?? 0), 0);
        expect(sum).toBe(c.cards_remaining);
      }
      if (c.status === "valid" && c.true_count_raw !== null) {
        expect(c.true_count_raw).toBeCloseTo(c.running_count / c.decks_remaining, 1);
        const counted = fx.details[t.table_id]!.cards.filter((x) => x.state === "counted").reduce((a, x) => a + x.tag, 0);
        expect(counted).toBe(c.running_count);
      }
    }
  });

  it("never recommends a wager on grey / non-valid / non-positive tables (product rule 5)", () => {
    for (const t of fx.tables) {
      const grey = t.condition === "grey" || t.count.status !== "valid" || !t.rules.rules_confirmed || t.stale || t.connection !== "connected";
      if (grey) expect(t.condition).toBe("grey");
      if (grey || (t.advantage?.mean ?? 0) <= 0) expect(t.wager?.amount).toBe(0);
      if (t.wager && t.wager.amount === 0) expect(t.wager.blocked_reasons.length).toBeGreaterThan(0);
      if (t.condition === "green") expect(t.advantage!.lo).toBeGreaterThan(0);
    }
  });

  it("labels all simulated data", () => {
    expect(fx.tables.every((t) => t.is_simulated)).toBe(true);
    for (const p of fx.providers.filter((x) => ["pragmatic", "evolution", "playtech"].includes(x.key))) {
      expect(p.enabled).toBe(false);
      expect(p.blocker).toBeTruthy();
    }
  });
});
