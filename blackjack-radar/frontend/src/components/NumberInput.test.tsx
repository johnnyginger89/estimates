import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import { NumberInput } from "./ui";

function Clamped({ initial }: { initial: number }) {
  const [v, setV] = useState<number | null>(initial);
  return <NumberInput ariaLabel="n" value={v} onChange={(x) => setV(Math.min(100, Math.max(0.01, x ?? 0.01)))} />;
}

describe("NumberInput", () => {
  it("shows the clamped value after blur even when the clamped value did not change", () => {
    render(<Clamped initial={0.01} />);
    const el = screen.getByLabelText("n") as HTMLInputElement;
    fireEvent.change(el, { target: { value: "-5" } });
    expect(el.value).toBe("-5"); // typing is not fought while focused
    fireEvent.blur(el);
    expect(el.value).toBe("0.01");
  });

  it("keeps an accepted value as typed", () => {
    render(<Clamped initial={1} />);
    const el = screen.getByLabelText("n") as HTMLInputElement;
    fireEvent.change(el, { target: { value: "2.5" } });
    fireEvent.blur(el);
    expect(el.value).toBe("2.5");
  });
});
