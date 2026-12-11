"""Unit tests never write receipts, simulate queue success, train, or open a model with pickle."""
import copy
import json
import unittest

from audit import Snapshot, audit, candidate, summarize
from server96 import check_manifest
from d54_runs import inspect_d54, diagnostics
from evidence import (JOBS, RELEASES, decode, model_evidence, queue_status,
                      verify_entries, verify_result, verify_artifacts, verify_files)
from protocol import CHAINS, PROJECT, sha

# The input revisions audited on 2026-12-11. Remote-tracking refs may move after this report.
PIN = {"main": "44ffc12d3b288c44d6e182362c52f4722054731e",
       "dev2": "2466c99312829ede189e8458c14509305a47cda8", "server96": "absent", "personal": "absent"}


def token(text):
    return sha(("UNIT-TEST-ONLY/" + text).encode())


def fields(chain):
    """Small in-memory field inputs for the schema validator. No event, actual file or receipt."""
    models = {JOBS[j]["model"]: token(j) for j in CHAINS[chain]}
    items = []
    for job in CHAINS[chain]:
        s = JOBS[job]
        for variant in ("raw", "ema"):
            items.append(dict(job=job, variant=variant, config_sha256=s["config_sha256"],
                              eval_sha256=s["eval_sha256"][variant], selection=s["selection"],
                              sha256=models[s["model"]], result=f"{job}/{variant}", parent=s["parent"],
                              parent_sha256=models.get(s["parent"]), tasks=len(s["tasks"])))
    return items


def flags(chain):
    """Exercise the aggregate boolean gate only. Never sent to the Git or queue adapters."""
    items = fields(chain)
    return dict(path="unit/"+chain, chain=chain, public_verified=True, original_files_verified=True,
                models=verify_entries(items, chain), results={e["result"]: dict(
                    json_sha256=token(e["result"]), content_sha256=token("body"+e["result"]), tasks=list(JOBS[e["job"]]["tasks"])) for e in items},
                run="unit-" + chain, commit=None, status=dict(train_exit=0, eval_exit=0, queue_exit=0))


SERVER_PIN = "29bdbcc7fcedf16cbf0585abc2c426d163dc0d39"


QUEUE_PIN = "40bc6db5fd6585a356869342247e364b45f22cc0"
ARRAY_PIN = "ce950ddac5fb777ec2d4cfb33f230f188da95729"
RELEASE_PIN = "420845f3234b58c5c3e0deb7f6d9e1e5a6cd3b37"


PM_PIN = "6df2d40531f4d9c026278d41e310aae8cc06c50e"
D54_DIAG_PIN = "49b17a2c14ace5ab1f21646db251abb7263d2928"
D54_W1_PIN = "8bcd0f13999f243641c3c4a80b94bf58210c5037"
D54_LAUNCH_PIN = "622a73f819f767360abcc35e8250f903365f4b45"
D54_FREEZE_PIN = "533f6d1bf760e618b6fd9c79a7a69ac4e636c2fc"
PERSONAL_PIN = "5346ac7d5dcc3fdb68af788bbe37a45afdc8a7a1"


class ServerTests(unittest.TestCase):
    def test_dev2_three_captures_same_training(self):
        result = audit({}, dict(PIN, dev2=PM_PIN, server96=D54_DIAG_PIN))
        self.assertFalse(result["errors"])
        self.assertEqual(len(result["history"]), 3)
        motor = result["history"][-1]
        self.assertEqual([s["cases"][0]["fp"] for s in motor["snapshots"]], [0, 12, 0])
        self.assertEqual(motor["train_events"], 26906)
        self.assertEqual(motor["pm_files_verified"], 81)
        self.assertEqual(motor["distinct_model_tracks"], 15)
        self.assertEqual(motor["unique_heldout_frames"], 5062)
        self.assertIsNone(motor["queue_exit"])
        self.assertFalse(motor["eligible"])
        self.assertFalse(result["formal_candidates"])
        self.assertEqual(result["verified_chains"], 0)

    def test_dev2_changed_file_rejected(self):
        from dev2_pm import check_pm
        snap = Snapshot("dev2", PM_PIN)
        old = snap.read
        snap.read = lambda p: old(p) + (b" " if p.endswith("/latest/summary.tsv") else b"")
        with self.assertRaisesRegex(ValueError, "PM checksums"):
            check_pm(snap, {})

    def test_d54_code_fix_is_not_a_diagnostic_receipt(self):
        activity, runs = inspect_d54(Snapshot("server96", D54_DIAG_PIN))
        self.assertFalse(activity["script_findings"] or activity["diagnostics"] or runs)
        self.assertIn("daily_diagnostic_start", activity)

    def setUp(self):
        self.snapshot = Snapshot("server96", SERVER_PIN)

    def change_job(self, code, field, value):
        original = self.snapshot.json

        def altered(path):
            result = original(path)
            if path.endswith("jobs.json"):
                result[code][field] = value
            return result
        self.snapshot.json = altered

    def test_server_r0_does_not_duplicate_legacy_or_complete_training(self):
        data = audit({}, dict(PIN, server96=SERVER_PIN))
        self.assertFalse(data["errors"])
        self.assertEqual(len(data["history"]), 3)
        self.assertEqual(len(data["published_r1"]), 2)
        self.assertFalse(data["formal_candidates"])
        self.assertEqual(data["verified_chains"], 0)
        facts = data["server96_inputs"]
        self.assertFalse(facts["eligible"])
        self.assertEqual((facts["modified_paths"], facts["ignored_legacy_changes"]), (10, 0))
        self.assertEqual(facts["split_rows"], 1185)
        self.assertEqual(facts["split_counts"], dict(train=858, validation=186, test=111, train_eval=30))

    def test_inherited_dev2_branch_does_not_replace_server_r0(self):
        data = audit({}, dict(PIN, server96=PIN["dev2"]))
        self.assertTrue(data["errors"])
        self.assertFalse(data["all_r2_verified"])

    def test_server_scripts_are_not_diagnostics(self):
        snap = Snapshot("server96", QUEUE_PIN)
        data, runs = inspect_d54(snap)
        self.assertFalse(runs or data["jobs"] or data["release_evaluations"] or data["diagnostics"])
        self.assertEqual(len(data["script_findings"]), 2)

    def test_weight_inventory_is_not_training(self):
        data, runs = inspect_d54(Snapshot("server96", ARRAY_PIN))
        self.assertFalse(runs or data["jobs"])
        self.assertEqual(data["release_trees"]["parameter_trees"], 22)
        self.assertEqual(len(data["script_findings"]), 1)

    def test_wrong_ema_content_hash(self):
        snap = Snapshot("server96", ARRAY_PIN)
        orig = snap.read
        def modified(name):
            value = orig(name)
            if name.endswith("weight_contents.tsv"):
                return value.replace(b"811ab13556855240", b"111ab13556855240")
            return value
        snap.read = modified
        with self.assertRaisesRegex(ValueError, "parameter trees"):
            inspect_d54(snap)

    def test_diagnostic_without_summary_cannot_pass(self):
        d = diagnostics(Snapshot("server96", ARRAY_PIN), "weight_all-unit")
        self.assertFalse(d["eligible_for_r2"])
        self.assertIsNone(d["exit_code"])

    def test_d54_release_is_not_training_or_completed_diagnostic(self):
        data, runs = inspect_d54(Snapshot("server96", RELEASE_PIN))
        records = data["release_evaluations"].values()
        self.assertEqual(sum(x["n_steps"] for x in records), 15037)
        self.assertEqual(sum(x["windows"] for x in records), 99)
        self.assertEqual(sum(x["dev2_cells"] for x in records), 693)
        self.assertEqual(sum(x["paper_cells"] for x in records), 342)
        self.assertEqual(sum(x["within_display_precision"] for x in records), 30)
        self.assertIn("daily_diagnostic_start", data)
        self.assertFalse(data["jobs"] or data["diagnostics"] or runs)

    def test_d54_rejects_tampered_release_exit(self):
        snap = Snapshot("server96", RELEASE_PIN)
        old = snap.json
        def altered(path):
            item = old(path)
            if path.endswith("/weight_all/result.json"):
                item["evaluation_exit_code"] = 1
            return item
        snap.json = altered
        with self.assertRaisesRegex(ValueError, "evaluator exit"):
            inspect_d54(snap)

    def test_d54_rejects_swapped_paper_delta(self):
        snap = Snapshot("server96", RELEASE_PIN)
        old = snap.read
        def altered(path):
            raw = old(path)
            if path.endswith("paper.tsv"):
                return raw.replace(b"0.5792437178129672", b"1.5792437178129672")
            return raw
        snap.read = altered
        with self.assertRaisesRegex(ValueError, "paper delta"):
            inspect_d54(snap)

    def test_two_real_w1_attempts_not_training(self):
        snap = Snapshot("server96", D54_W1_PIN)
        inputs = check_manifest(snap)
        activity, runs = inspect_d54(snap)
        self.assertFalse(runs or activity["jobs"])
        first, second = activity["diagnostics"]
        self.assertEqual((first["attempts"], first["exit_code"], first["observed_parameter_changes"]), (1,1,0))
        self.assertIsNone(first["last_grad_finite"])
        self.assertEqual((second["attempts"], second["accepted_updates"], second["skipped_nonfinite"]), (12,6,6))
        self.assertEqual([r["attempts"] for r in second["windows"]], [4,6,2])
        self.assertEqual([r["skipped_nonfinite"] for r in second["windows"]], [2,4,0])
        self.assertFalse(first["eligible_for_r2"] or second["eligible_for_r2"])
        self.assertEqual(inputs["dataset_sha256"], check_manifest(self.snapshot)["dataset_sha256"])

    def test_d54_skip_miscount_cannot_pass(self):
        snap = Snapshot("server96", D54_W1_PIN)
        read = snap.read
        def altered(path):
            raw = read(path)
            if path.endswith("/windows.tsv"):
                return raw.replace(b"128\t16\t4\t2", b"128\t16\t4\t0")
            return raw
        snap.read = altered
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            inspect_d54(snap)

    def test_d54_peak_mismatch(self):
        snap = Snapshot("server96", D54_W1_PIN)
        old = snap.json
        def altered(path):
            doc = old(path)
            if path.endswith("/peak.json"):
                doc["all"]["card_mib"] += 1
            return doc
        snap.json = altered
        with self.assertRaisesRegex(ValueError, "peak"):
            inspect_d54(snap)

    def test_d54_w1_started_not_completed_and_personal_git(self):
        doc = audit({}, dict(PIN, dev2=PM_PIN, server96=D54_LAUNCH_PIN, personal=PERSONAL_PIN))
        self.assertFalse(doc["errors"])
        self.assertEqual(doc["supplemental_r3r"]["tasks"], 24)
        self.assertEqual(doc["supplemental_r3r"]["commit"], PERSONAL_PIN)
        self.assertEqual(len(doc["multiple_run_ids"]["weight"]), 3)
        self.assertEqual(doc["jobs"][0]["run"], "W1-weight_all-znegww3m")
        self.assertIsNone(doc["jobs"][0]["train_exit"])
        self.assertIsNone(doc["jobs"][0]["eval_exit"])
        self.assertFalse(doc["formal_candidates"])
        self.assertFalse(doc["all_r2_verified"])
        a = doc["server96_inputs"]["activity"]
        self.assertEqual(list(a["reported_status"].values()).count("pending"), 14)
        self.assertIsNone(a["jobs"]["W1"]["progress"])
        self.assertEqual(a["jobs"]["W1"]["reported"], "training")
        last = a["diagnostics"][-1]
        self.assertEqual((last["job"],last["attempts"],last["rejected"],last["accepted_updates"]),
                         ("force_sensor", 82,76,6))

    def test_d54_changed_recheck_fails(self):
        snap = Snapshot("server96", D54_LAUNCH_PIN)
        old = snap.json
        def corrupt(path):
            item = old(path)
            if path.endswith("/recheck.json"):
                item["csv_sha256"] = token("corrupt")
            return item
        snap.json = corrupt
        with self.assertRaisesRegex(ValueError, "R0 recheck"):
            inspect_d54(snap)

    def test_d54_launch_cannot_claim_checkpoint_early(self):
        snap = Snapshot("server96", D54_LAUNCH_PIN)
        old = snap.json
        def corrupt(path):
            item = old(path)
            if path.endswith("/W1/manifest.json"):
                item["checkpoint_sha256"] = token("missing")
            return item
        snap.json = corrupt
        with self.assertRaisesRegex(ValueError, "incomplete state"):
            inspect_d54(snap)

    def test_d54_dispatch_matches_peak(self):
        snap = Snapshot("server96", D54_LAUNCH_PIN)
        old = snap.json
        def corrupt(path):
            item = old(path)
            if path.endswith("/dispatch.json"):
                item["diagnostic_peaks"]["S1"]["320"]["card_mib"] += 1
            return item
        snap.json = corrupt
        with self.assertRaisesRegex(ValueError, "dispatch peak"):
            inspect_d54(snap)

    def test_d54_first_losses_are_not_training_exit(self):
        data, runs = inspect_d54(Snapshot("server96", D54_FREEZE_PIN))
        w = data["jobs"]["W1"]
        self.assertFalse(runs or w["original_files_verified"] or data["issues"])
        self.assertEqual((w["progress"]["epoch"], w["progress"]["events"], w["progress"]["current_window"]),
                         (9,10,128))
        self.assertEqual(w["progress"]["test_count"], 0)
        self.assertIsNone(w["train_exit"])
        self.assertIsNone(w["eval_exit"])

    def test_d54_wrong_curriculum_fails(self):
        snap = Snapshot("server96", D54_FREEZE_PIN)
        old = snap.json
        def corrupt(path):
            item = old(path)
            if path.endswith("/W1/progress.json"):
                item["current_window"] = 256
            return item
        snap.json = corrupt
        with self.assertRaisesRegex(ValueError, "curriculum"):
            inspect_d54(snap)

    def test_server_wrong_parent(self):
        self.change_job("W4", "parent", "W3")
        with self.assertRaisesRegex(ValueError, "job fields W4"):
            check_manifest(self.snapshot)

    def test_server_no_motor_claim(self):
        self.change_job("external-M", "platform", "D54")
        with self.assertRaisesRegex(ValueError, "job fields external-M"):
            check_manifest(self.snapshot)

    def test_server_wrong_split(self):
        self.change_job("W4", "dataset_sha256", token("foreign"))
        with self.assertRaisesRegex(ValueError, "split digest W4"):
            check_manifest(self.snapshot)

    def test_server_reordered_split(self):
        original = self.snapshot.read

        def altered(path):
            data = original(path)
            if path.endswith("splits.tsv"):
                rows = data.splitlines(True)
                rows[1], rows[2] = rows[2], rows[1]
                return b"".join(rows)
            return data

        self.snapshot.read = altered
        with self.assertRaisesRegex(ValueError, "split digest"):
            check_manifest(self.snapshot)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.items = fields("weight")
        self.ref = JOBS["weight_all"]
        self.r1 = PROJECT / "reports/phase1/r1"
        self.data = (self.r1 / "official/weight_all_eval.json").read_bytes()

    def test_all_16_configs_schema(self):
        self.assertEqual((len(CHAINS), len(JOBS)), (8, 16))
        for chain in CHAINS:
            self.assertEqual(len(verify_entries(fields(chain), chain)), len(CHAINS[chain]))

    def test_missing_training_chain(self):
        full = [flags(c) for c in CHAINS]
        self.assertTrue(summarize(full, [], [])["all_r2_verified"])
        for i in range(8):
            self.assertFalse(summarize(full[:i] + full[i+1:], [], [])["all_r2_verified"])

    def test_termination_must_be_proven(self):
        for field in ("train_exit", "eval_exit", "queue_exit"):
            for value in (1, -9, None, "0", False):
                chains = [flags(c) for c in CHAINS]
                chains[0]["status"][field] = value
                self.assertFalse(summarize(chains, [], [])["all_r2_verified"])

    def test_reserialized_result_is_still_duplicate(self):
        a, b = flags("weight"), flags("motor")
        b["results"]["motor_condition/raw"]["content_sha256"] = a["results"]["weight_all/raw"]["content_sha256"]
        result = summarize([a, b], [], [])
        self.assertEqual(result["verified_chains"], 0)
        self.assertEqual(result["repeated_formal_evidence"][0]["kind"], "content")

    def test_distinguish_missing_model_from_missing_evaluation(self):
        class InMemory:
            platform = "server96"
            commit = None

            def read(self, name):
                if name.endswith("/checkpoints.json"):
                    return json.dumps(entries).encode()
                raise KeyError(name)

        entries = fields("weight")
        result = candidate(InMemory(), "unit/R2-weight", None, [])
        self.assertIn("评估不完整", result["state"])
        self.assertFalse(result["public_verified"])
        entries[0]["sha256"] = ""
        result = candidate(InMemory(), "unit/R2-weight", None, [])
        self.assertIn("模型", result["state"])
        self.assertFalse(result["public_verified"])

    def test_missing_model_bytes_even_with_digest(self):
        with self.assertRaisesRegex(ValueError, "missing or unsafe"):
            model_evidence(self.r1, {"missing.pkl": token("missing")})

    def test_missing_model_digest(self):
        self.items[0]["sha256"] = ""
        with self.assertRaisesRegex(ValueError, "model"):
            verify_entries(self.items, "weight")

    def test_cannot_substitute_release_model(self):
        self.items[0]["sha256"] = RELEASES["omx_weight_all.pkl"]
        with self.assertRaisesRegex(ValueError, "release"):
            verify_entries(self.items, "weight")

    def test_incorrect_parent_hash(self):
        self.items[2]["parent_sha256"] = token("foreign")
        with self.assertRaisesRegex(ValueError, "parent"):
            verify_entries(self.items, "weight")

    def test_fork_is_not_sequential_parent(self):
        self.items[6]["parent"] = JOBS["weight_all_ft2"]["model"]
        self.items[6]["parent_sha256"] = self.items[4]["sha256"]
        with self.assertRaisesRegex(ValueError, "parent"):
            verify_entries(self.items, "weight")

    def test_wrong_training_config(self):
        self.items[3]["config_sha256"] = token("foreign")
        with self.assertRaisesRegex(ValueError, "training config"):
            verify_entries(self.items, "weight")

    def test_wrong_ema_config(self):
        self.items[1]["eval_sha256"] = self.items[0]["eval_sha256"]
        with self.assertRaisesRegex(ValueError, "evaluation config"):
            verify_entries(self.items, "weight")

    def test_best_test_not_best_train_for_motor(self):
        entries = fields("motor")
        entries[0]["selection"] = "best_test"
        with self.assertRaisesRegex(ValueError, "selection"):
            verify_entries(entries, "motor")

    def test_train_only_no_evaluation(self):
        with self.assertRaises(KeyError):
            verify_files({}.__getitem__, self.items)
        with self.assertRaisesRegex(ValueError, "missing"):
            verify_entries(self.items[:-1], "weight")

    def test_task_count_in_checkpoint_list(self):
        self.items[2]["tasks"] -= 1
        with self.assertRaisesRegex(ValueError, "task count"):
            verify_entries(self.items, "weight")

    def test_real_failure_cannot_pass(self):
        path = PROJECT / "reports/phase1/supplement_20261210/evidence/r2_incident.json"
        lines = decode(path.read_bytes())["queue_events"]
        for events in (lines, lines[:1], lines[:-1], lines + lines):
            with self.assertRaises(ValueError):
                queue_status(("\n".join(events)+"\n").encode(), list(CHAINS), "weight")

    def test_no_unverified_models_even_with_clean_public_evidence(self):
        full = [flags(c) for c in CHAINS]
        full[-1]["original_files_verified"] = False
        result = summarize(full, [], [])
        self.assertEqual(result["verified_chains"], 7)
        self.assertFalse(result["all_r2_verified"])

    def test_duplicate_run_is_not_double_counted(self):
        duplicate = flags("weight")
        result = summarize([duplicate, copy.deepcopy(duplicate)], [], [])
        self.assertTrue(result["repeated_formal_evidence"])
        self.assertEqual(result["verified_jobs"], 0)

    def test_duplicate_result_across_different_runs(self):
        a, b = flags("weight"), flags("motor")
        b["results"]["motor_condition/raw"]["json_sha256"] = a["results"]["weight_all/raw"]["json_sha256"]
        result = summarize([a, b], [], [])
        self.assertEqual(result["verified_chains"], 0)
        self.assertEqual(result["repeated_formal_evidence"][0]["kind"], "result")

    def test_wrong_result_file_digest(self):
        with self.assertRaisesRegex(ValueError, "result hash"):
            verify_result(self.data+b" ", sha(self.data), self.ref)

    def test_correct_digest_wrong_task(self):
        data = decode(self.data)
        data["other"] = data.pop("pick_place_200g")
        raw = json.dumps(data).encode()
        with self.assertRaisesRegex(ValueError, "task set"):
            verify_result(raw, sha(raw), self.ref)

    def test_correct_digest_wrong_length(self):
        data = decode(self.data)
        data["pick_place_200g"]["n_steps"] += 1
        raw = json.dumps(data).encode()
        with self.assertRaisesRegex(ValueError, "step count"):
            verify_result(raw, sha(raw), self.ref)

    def test_artifact_source_mismatch(self):
        from evidence import table
        rows = [r for r in table((self.r1/"artifacts.tsv").read_bytes()) if r["group"] == "weight_all"]
        rows[1]["source"] = rows[0]["source"]
        with self.assertRaisesRegex(ValueError, "artifact source"):
            verify_artifacts(rows, self.ref, sha(self.data))

    def test_duplicate_json_and_nonfinite(self):
        for invalid in (b'{"n":0,"n":1}', b'{"n":NaN}', b'{"n":1e999}'):
            with self.assertRaises(ValueError):
                decode(invalid)

    def test_real_two_branches_fail_closed(self):
        data = audit({}, PIN)
        self.assertFalse(data["errors"])
        self.assertEqual([r["train_exit"] for r in data["history"]], [1, 1, None])
        self.assertEqual(len(data["multiple_run_ids"]["weight"]), 2)
        self.assertEqual(len(data["history"][-1]["cases"]), 7)
        self.assertEqual(sum(r["windows"] for r in data["published_r1"]), 424)
        self.assertFalse(data["all_r2_verified"])
        self.assertEqual(data["verified_chains"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
