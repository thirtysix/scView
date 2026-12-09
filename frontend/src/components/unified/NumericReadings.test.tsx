import { describe, it, expect } from "vitest";
import { render, screen, within } from "@testing-library/react";
import type { NumericReading } from "@/api/de";
import { NumericReadings, readingSummary } from "./NumericReadings";

const STAGE: NumericReading = {
  unit: "year",
  n_values: 3,
  rows: [
    { value: "20-year-old stage", number: 20, n_samples: 2 },
    { value: "54-year-old stage", number: 54, n_samples: 1 },
    { value: "80 year-old and over stage", number: 80, n_samples: 3 },
  ],
};

describe("NumericReadings", () => {
  it("renders nothing without a text covariate (older servers, plain numbers)", () => {
    const { container } = render(<NumericReadings readings={undefined} />);
    expect(container.innerHTML).toBe("");
    render(<NumericReadings readings={{}} />);
    expect(screen.queryByTestId("de-numeric-readings")).toBeNull();
  });

  it("lists each text value with the number fitted, collapsed under a summary", () => {
    render(<NumericReadings readings={{ development_stage: STAGE }} />);
    const box = screen.getByTestId("de-numeric-readings");
    const details = box.querySelector("details")!;
    expect(details.open).toBe(false);
    expect(within(box).getByText(
      "development_stage: 3 text values read as numbers (unit: year), fitted as one slope")).toBeTruthy();
    const rows = within(box).getAllByRole("row").slice(1).map((r) =>
      Array.from(r.querySelectorAll("td")).map((td) => td.textContent));
    expect(rows).toEqual([["20-year-old stage", "20", "2"], ["54-year-old stage", "54", "1"],
      ["80 year-old and over stage", "80", "3"]]);
    // Every row shown: no cap line.
    expect(screen.queryByTestId("cap-note")).toBeNull();
    expect(within(box).getByText("Number").getAttribute("title")).toBe("The number fitted for this value");
  });

  it("names the cap when the server listed only some values", () => {
    render(<NumericReadings readings={{ age: { ...STAGE, n_values: 75 } }} />);
    expect(screen.getByTestId("cap-note").textContent).toBe("Top 3 of 75 by number, smallest first.");
  });

  it("leaves the unit out when the values had no unit word", () => {
    expect(readingSummary("age", { unit: null, n_values: 1, rows: [] })).toBe(
      "age: 1 text value read as numbers, fitted as one slope");
  });
});
