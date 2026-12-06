import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SubstationSLD } from "../SubstationSLD";

describe("read-only substation SLD", () => {
  it("shows buses, transformer, power flow and sample breaker status", () => {
    render(<SubstationSLD />);
    expect(screen.getByText("132 kV BUS A")).toBeTruthy();
    expect(screen.getByText("T1 · 40 MVA")).toBeTruthy();
    expect(screen.getByText("FEEDER 2")).toBeTruthy();
    expect(screen.getByText(/no live field telemetry or breaker control/i)).toBeTruthy();
  });

  it("lets an operator inspect a breaker but never changes or commands its state", () => {
    render(<SubstationSLD />);
    fireEvent.click(screen.getByRole("button", { name: /CB-101/ }));
    expect(screen.getByText(/Breaker commands are disabled/)).toBeTruthy();
    expect(screen.getByText("CLOSED")).toBeTruthy();
  });
});
