/* test-node.js — the entry point a checker looks for.
 *
 * The suite is `tests/test_tools.py`, a smoke script that prints one `ok` line per check and
 * "all checks passed" at the end — no count, so the number in the README could not be checked against
 * anything. This runs it, counts the checks and prints the total in the fleet's own shape.
 *
 * One section is skipped when torch is not installed, and the script says so in words ("skip  torch is
 * not installed here"). A skipped section is not a failure — the script itself exits 0 — so the skip is
 * counted and reported, not turned into a failure.
 */
"use strict";
const { spawnSync } = require("child_process");
const path = require("path");

const run = spawnSync("python3", [path.join(__dirname, "tests", "test_tools.py")], { cwd: __dirname, encoding: "utf8", timeout: 300000 });
const out = String(run.stdout || "") + String(run.stderr || "");
const passed = (out.match(/^  ok /gm) || []).length;
const skipped = (out.match(/^  skip /gm) || []).length;
if (run.status !== 0) {
  console.error(out.trim().split("\n").slice(-4).join("\n"));
}
console.log("\n" + passed + " passed, " + (run.status === 0 ? 0 : 1) + " failed" + (skipped ? ", " + skipped + " skipped" : ""));
process.exit(run.status === 0 ? 0 : 1);
