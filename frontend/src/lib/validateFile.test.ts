import { describe, expect, it } from "vitest";
import { DEFAULT_CONTRACT, validateFile } from "./validateFile";

const MB = 1024 * 1024;

describe("validateFile", () => {
  it("accepts PNG and JPEG under the limit", () => {
    expect(validateFile({ name: "a.png", size: MB, type: "image/png" })).toBeNull();
    expect(validateFile({ name: "a.jpg", size: MB, type: "image/jpeg" })).toBeNull();
  });

  it("rejects empty files", () => {
    expect(validateFile({ name: "a.png", size: 0, type: "image/png" })).toMatch(/empty/);
  });

  it("rejects unsupported types", () => {
    expect(validateFile({ name: "a.webp", size: MB, type: "image/webp" })).toMatch(/Unsupported/);
    expect(validateFile({ name: "a", size: MB, type: "" })).toMatch(/Unsupported/);
  });

  it("rejects files over the limit", () => {
    expect(validateFile({ name: "a.png", size: 11 * MB, type: "image/png" })).toMatch(/limit is 10 MB/);
  });

  it("follows a custom contract from the API", () => {
    const contract = { ...DEFAULT_CONTRACT, max_upload_mb: 20 };
    expect(validateFile({ name: "a.png", size: 11 * MB, type: "image/png" }, contract)).toBeNull();
  });
});
