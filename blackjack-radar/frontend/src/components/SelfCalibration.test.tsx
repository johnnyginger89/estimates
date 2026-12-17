import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { SelfCalibration } from "../api/types";
import { SelfCalibrationBadge, SelfCalibrationMeter } from "./ui";

const base: SelfCalibration = {
  status: "learning",
  required: 300,
  streak: 123,
  verified: 140,
  mismatches: 2,
  unverified: 9,
  rounds: 151,
  accuracy: 140 / 142,
  calibrated_since: null,
  tested_on_real_stream: false,
};

describe("SelfCalibrationBadge", () => {
  it("shows LEARNING n/N and the mismatch count while learning", () => {
    render(<SelfCalibrationBadge sc={base} />);
    expect(screen.getByText("LEARNING 123/300")).toBeTruthy();
    expect(screen.getByText("2 mismatches")).toBeTruthy();
  });

  it("shows SELF-CALIBRATED once the gate unlocked", () => {
    render(<SelfCalibrationBadge sc={{ ...base, status: "calibrated", streak: 300, mismatches: 1 }} />);
    expect(screen.getByText("SELF-CALIBRATED")).toBeTruthy();
    expect(screen.getByText("1 mismatch")).toBeTruthy();
  });

  it("meter shows verified, mismatches and accuracy", () => {
    render(<SelfCalibrationMeter sc={base} />);
    expect(screen.getByText(/verified 140 · mismatches 2 · accuracy 98\.6%/)).toBeTruthy();
    expect(screen.getByRole("meter").getAttribute("aria-valuenow")).toBe("123");
  });
});
