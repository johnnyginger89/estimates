import { describe, expect, it } from "vitest";
import type { DesktopTableConfig } from "../api/types";
import {
  clampRegion,
  displayToScreen,
  dragToRegion,
  moveRegion,
  rectFromPoints,
  regionOverlap,
  regionProblems,
  sameTables,
  screenPerDisplay,
  screenToDisplay,
  suggestId,
  tableProblems,
  type ViewGeometry,
} from "./regionMath";

// a 2560x1500 monitor, snapshot downscaled to 1600x938 (scale 1.6), shown 800 css px wide
const G: ViewGeometry = {
  scale: 1.6,
  imageWidth: 1600,
  imageHeight: 938,
  displayWidth: 800,
  displayHeight: 469,
  monitorWidth: 2560,
  monitorHeight: 1500,
};

const T = (over: Partial<DesktopTableConfig> = {}): DesktopTableConfig => ({
  id: "t1",
  name: "Table 1",
  monitor: 1,
  region: [40, 68, 1200, 675],
  profile: "synthetic-demo",
  enabled: true,
  ...over,
});

describe("region maths: snapshot <-> screen coordinates", () => {
  it("screen px per css px combines the display shrink and the snapshot scale", () => {
    const { sx, sy } = screenPerDisplay(G);
    expect(sx).toBeCloseTo(3.2, 6); // (1600 / 800) * 1.6
    expect(sy).toBeCloseTo(3.2, 6);
  });

  it("maps display points to screen and back", () => {
    expect(displayToScreen(G, 100, 50)).toEqual({ x: 320, y: 160 });
    const r = screenToDisplay(G, [320, 160, 1280, 720]);
    expect(r.x).toBeCloseTo(100);
    expect(r.y).toBeCloseTo(50);
    expect(r.w).toBeCloseTo(400);
    expect(r.h).toBeCloseTo(225);
  });

  it("a snapshot shown at its natural size maps by `scale` alone", () => {
    const g = { ...G, displayWidth: 1600, displayHeight: 938 };
    expect(displayToScreen(g, 10, 10)).toEqual({ x: 16, y: 16 });
  });

  it("HiDPI-style snapshot (scale < 1) still maps to monitor coordinates", () => {
    const g: ViewGeometry = { ...G, scale: 0.5, imageWidth: 2560, imageHeight: 1500, displayWidth: 1280, displayHeight: 750, monitorWidth: 1280, monitorHeight: 750 };
    expect(displayToScreen(g, 100, 100)).toEqual({ x: 100, y: 100 });
  });

  it("normalises a drag in any direction", () => {
    expect(rectFromPoints(10, 20, 5, 2)).toEqual({ x: 5, y: 2, w: 5, h: 18 });
  });

  it("drag -> rounded, clamped screen region", () => {
    expect(dragToRegion(G, 12.5, 21.25, 387.5, 232.5)).toEqual([40, 68, 1200, 676]);
    // dragged beyond the bottom-right corner: clamped into the monitor
    expect(dragToRegion(G, 700, 400, 900, 600)).toEqual([2240, 1280, 320, 220]);
    // dragged from outside the top-left
    expect(dragToRegion(G, -50, -50, 100, 100)).toEqual([0, 0, 320, 320]);
  });

  it("clampRegion keeps regions inside and positive", () => {
    expect(clampRegion({ x: -10, y: 5, w: 100, h: 3000 }, 2560, 1500)).toEqual([0, 5, 90, 1495]);
  });

  it("moving keeps the size and stays inside the monitor", () => {
    expect(moveRegion(G, [40, 68, 1200, 675], 10, 10)).toEqual([72, 100, 1200, 675]);
    expect(moveRegion(G, [40, 68, 1200, 675], 5000, 5000)).toEqual([1360, 825, 1200, 675]);
    expect(moveRegion(G, [40, 68, 1200, 675], -5000, -5000)).toEqual([0, 0, 1200, 675]);
  });
});

describe("region validation", () => {
  const mon = { width: 2560, height: 1500 };
  it("accepts a region inside the monitor", () => {
    expect(regionProblems([40, 68, 1200, 675], mon)).toEqual([]);
  });
  it("rejects small, outside or fractional regions", () => {
    expect(regionProblems([0, 0, 100, 50], mon).join()).toMatch(/at least 160×90/);
    expect(regionProblems([2000, 0, 1200, 675], mon).join()).toMatch(/not completely inside/);
    expect(regionProblems([0.5, 0, 1200, 675], mon).join()).toMatch(/whole numbers/);
    expect(regionProblems([0, 0, 1200, 675], undefined).join()).toMatch(/monitor not found/);
  });

  it("table list: duplicate ids, bad ids, unknown profiles, missing monitor", () => {
    const monitors = [{ index: 1, width: 2560, height: 1500 }];
    const p = tableProblems(
      [T(), T({ name: "B" }), T({ id: "bad id!" }), T({ id: "t4", profile: "nope" }), T({ id: "t5", monitor: 2 }), T({ id: "t6", name: "  " })],
      monitors,
      ["synthetic-demo"],
    );
    expect(p.get(0)!.join()).toMatch(/duplicate id t1/);
    expect(p.get(1)!.join()).toMatch(/duplicate id t1/);
    expect(p.get(2)!.join()).toMatch(/id:/);
    expect(p.get(3)!.join()).toMatch(/unknown profile nope/);
    expect(p.get(4)!.join()).toMatch(/monitor not found/);
    expect(p.get(5)!.join()).toMatch(/name is required/);
    expect(tableProblems([T()], monitors, ["synthetic-demo"]).size).toBe(0);
    // profiles not loaded yet: not reported as unknown
    expect(tableProblems([T({ profile: "x" })], monitors, null).size).toBe(0);
  });
});

describe("overlapping regions (the same window marked twice)", () => {
  const monitors = [{ index: 1, width: 2560, height: 1500 }];
  it("regionOverlap is the shared part of the smaller region", () => {
    expect(regionOverlap([0, 0, 100, 100], [200, 0, 100, 100])).toBe(0);
    expect(regionOverlap([0, 0, 100, 100], [100, 0, 100, 100])).toBe(0);
    expect(regionOverlap([0, 0, 100, 100], [10, 10, 50, 50])).toBe(1);
    expect(regionOverlap([0, 0, 100, 100], [50, 0, 100, 100])).toBeCloseTo(0.5);
  });
  it("two enabled regions over the same window are a problem; disabled or other-monitor ones are not", () => {
    const a = T({ id: "a" });
    const b = T({ id: "b", region: [42, 69, 1198, 673] });
    const p = tableProblems([a, b], monitors, ["synthetic-demo"]);
    expect(p.get(0)!.join()).toMatch(/overlaps b by 100%/);
    expect(p.get(1)!.join()).toMatch(/overlaps a/);
    expect(tableProblems([a, { ...b, enabled: false }], monitors, ["synthetic-demo"]).size).toBe(0);
    expect(tableProblems([a, T({ id: "c", region: [1300, 68, 1200, 675] })], monitors, ["synthetic-demo"]).size).toBe(0);
  });
});

describe("helpers", () => {
  it("suggestId slugs and de-duplicates", () => {
    expect(suggestId("Blackjack 3", [])).toBe("blackjack-3");
    expect(suggestId("Blackjack 3", ["blackjack-3", "blackjack-3-2"])).toBe("blackjack-3-3");
    expect(suggestId("!!!", [])).toBe("table");
  });
  it("sameTables compares the config fields", () => {
    expect(sameTables([T()], [T()])).toBe(true);
    expect(sameTables([T()], [T({ region: [40, 68, 1200, 676] })])).toBe(false);
    expect(sameTables([T()], [T({ enabled: false })])).toBe(false);
  });
});
