/**
 * Writes the typed fixture set (src/mocks/fixtures.ts) to JSON for the
 * screenshot harness. Usage: npx vite-node scripts/dump-fixtures.ts <out.json>
 */
import { writeFileSync } from "node:fs";
import { buildFixtures } from "../src/mocks/fixtures";

const out = process.argv[2];
if (!out) {
  console.error("usage: vite-node scripts/dump-fixtures.ts <out.json>");
  process.exit(2);
}
const f = buildFixtures();
writeFileSync(out, JSON.stringify(f));
for (const t of f.tables) {
  console.log(
    `${t.table_id.padEnd(9)} ${t.count.status.padEnd(11)} rc=${String(t.count.running_count).padStart(4)} tc=${String(t.count.true_count).padStart(5)} pen=${t.count.penetration_pct.toFixed(1)} adv=${((t.advantage?.mean ?? 0) * 100).toFixed(2)}% [${((t.advantage?.lo ?? 0) * 100).toFixed(2)}, ${((t.advantage?.hi ?? 0) * 100).toFixed(2)}] ${t.condition} wager=${t.wager?.amount}`,
  );
}
