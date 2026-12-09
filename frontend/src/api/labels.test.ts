import { describe, it, expect, vi, afterEach } from "vitest";
import { labelCells } from "./labels";

afterEach(() => vi.unstubAllGlobals());

function ok(body: unknown) {
  return vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify(body), { status: 200 })));
}

describe("labelCells", () => {
  it("sends a small selection as indices", async () => {
    const fetchMock = ok({ column: "c", label: "a", n_cells: 2, created: true, previous: [] });
    vi.stubGlobal("fetch", fetchMock);
    await labelCells("ds", { column: "c", label: "a", indices: [3, 1], nCells: 1000, newColumn: true });
    const body = JSON.parse(fetchMock.mock.calls[0]![1].body);
    expect(body.indices).toEqual([1, 3]);
    expect(body.bitmask).toBeUndefined();
  });

  it("sends a large selection as a bitmask under the server's body cap", async () => {
    // QA round 12: 180,235 cells as a list of indices was over the 512 KB JSON cap.
    const n = 709_372;
    const indices = Array.from({ length: 180_235 }, (_, i) => i * 3);
    const fetchMock = ok({ column: "c", label: "a", n_cells: indices.length, created: true, previous: [] });
    vi.stubGlobal("fetch", fetchMock);
    await labelCells("ds", { column: "c", label: "a", indices, nCells: n, newColumn: true });
    const raw: string = fetchMock.mock.calls[0]![1].body;
    const body = JSON.parse(raw);
    expect(body.indices).toBeUndefined();
    expect(body.n_cells).toBe(n);
    expect(raw.length).toBeLessThan(512 * 1024);
    const bytes = Uint8Array.from(atob(body.bitmask), (c) => c.charCodeAt(0));
    expect(bytes[0]).toBe(0b01001001); // cells 0, 3, 6
  });
});
