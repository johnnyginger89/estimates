/** Option lists mirroring backend enums (bjradar.core.counting). */
import type { CountingSystemKey, TrueCountRounding } from "../api/types";

export const SYSTEM_OPTIONS: { key: CountingSystemKey; name: string }[] = [
  { key: "hilo", name: "Hi-Lo" },
  { key: "ko", name: "Knock-Out (KO)" },
  { key: "hiopt1", name: "Hi-Opt I" },
  { key: "hiopt2", name: "Hi-Opt II" },
  { key: "omega2", name: "Omega II" },
  { key: "zen", name: "Zen Count" },
  { key: "halves", name: "Wong Halves" },
];

export const ROUNDING_OPTIONS: { key: TrueCountRounding; name: string }[] = [
  { key: "floor", name: "floor" },
  { key: "truncate", name: "truncate" },
  { key: "nearest", name: "nearest" },
  { key: "half", name: "nearest 0.5" },
  { key: "exact", name: "exact" },
];
