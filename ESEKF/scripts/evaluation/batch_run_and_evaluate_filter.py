"""
Runs the filter with the current code over all recordings and evaluates the result in one go,
to try out a change of the filter on all recordings with a single call.

Run from ESEKF/scripts/evaluation/:
    python batch_run_and_evaluate_filter.py

Asks for the version (new or existing, an existing one is overwritten), its description and whether the
filter results are drawn into the videos, afterwards everything runs without any further input.
The steps run one after the other, a step only starts when the previous one is finished for every recording,
within a step the recordings (and global/local) run in parallel (one process each):

    running             batch_run_filter.py
    postprocessing      postprocess_filter_results.py, postprocess_ground_truth.py
    metrics             count_speaker_ids.py, create_cost_matrix_in_long_form.py,
                        create_error_per_entity_table.py, create_rmse_table.py,
                        create_hota_per_alpha_table.py, create_hota_table.py, create_metrics_summary.py
    visualization       plot_error_per_entity.py, plot_hota.py
    videos (optional)   draw_filter_results_of_version_in_video.py

Errors:
    an error while running the filter stops everything
    afterwards an error of one recording only marks this recording as failed in that step,
    the steps that need that step are skipped for this recording, all other recordings go on,
    a step over all recordings (rmse table, hota table, summary, DetA vs AssA) is skipped
    as soon as one recording failed in a step it needs
    files of a failed recording from an earlier run of the version are not deleted, only reported

Every step ends with its time (Timer) and a divider, everything is also written to <version>/run_log.txt.
"""

import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

from tqdm import tqdm

from batch_runs_in_parallel.batch_run_filter import (
    batch_run_filter_of_version,
    prompt_description,
)
from batch_runs_in_parallel.postprocess_filter_results import postprocess_filter_run
from batch_runs_in_parallel.postprocess_ground_truth import postprocess_ground_truth_run
from esekf_config import FILTER_HISTORY_FILE_NAME, PRED_AND_GT_FILES, VERSION_RESULTS_DIR
from metrics_evaluation.count_speaker_ids import count_speaker_ids
from metrics_evaluation.create_cost_matrix_in_long_form import write_cost_matrix
from metrics_evaluation.create_error_per_entity_table import write_error_per_entity_table
from metrics_evaluation.create_hota_per_alpha_table import write_hota_per_alpha
from metrics_evaluation.create_hota_table import write_hota_table_of_version
from metrics_evaluation.create_metrics_summary import write_metrics_summary_of_version
from metrics_evaluation.create_rmse_table import write_rmse_table_of_version
from metrics_evaluation.plot_error_per_entity import plot_error_per_entity
from metrics_evaluation.plot_hota import (
    plot_deta_vs_assa_of_version,
    plot_hota_over_alpha_of_recording,
)
from modules.definitions.helper_funcs import Timer
from modules.evaluation.find_and_read_filter_runs_of_version import data_file, filter_runs
from modules.evaluation.read_and_update_report_of_version import update_report_of_version
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_new_or_existing_version,
)
from visualization.draw_filter_results_of_version_in_video import draw_recording

RUN_LOG_FILE_NAME = "run_log.txt"

# step names (script names), also used in "requires"
FILTER_RUN = "batch_run_filter.py"
POSTPROCESS_FILTER = "postprocess_filter_results.py"
POSTPROCESS_GROUND_TRUTH = "postprocess_ground_truth.py"
COUNT_SPEAKER_IDS = "count_speaker_ids.py"
COST_MATRIX = "create_cost_matrix_in_long_form.py"
ERROR_PER_ENTITY = "create_error_per_entity_table.py"
RMSE_TABLE = "create_rmse_table.py"
HOTA_PER_ALPHA = "create_hota_per_alpha_table.py"
HOTA_TABLE = "create_hota_table.py"
METRICS_SUMMARY = "create_metrics_summary.py"
PLOT_ERROR_PER_ENTITY = "plot_error_per_entity.py"
PLOT_HOTA_OVER_ALPHA = "plot_hota.py (HOTA over α)"
PLOT_DETA_VS_ASSA = "plot_hota.py (DetA vs AssA)"
DRAW_VIDEOS = "draw_filter_results_of_version_in_video.py"
# the step names are padded to this width, so the timings in run_log.txt start in one column
STEP_NAME_WIDTH = max(
    len(step)
    for step in [
        FILTER_RUN,
        POSTPROCESS_FILTER,
        POSTPROCESS_GROUND_TRUTH,
        COUNT_SPEAKER_IDS,
        COST_MATRIX,
        ERROR_PER_ENTITY,
        RMSE_TABLE,
        HOTA_PER_ALPHA,
        HOTA_TABLE,
        METRICS_SUMMARY,
        PLOT_ERROR_PER_ENTITY,
        PLOT_HOTA_OVER_ALPHA,
        PLOT_DETA_VS_ASSA,
        DRAW_VIDEOS,
    ]
)


def main():
    version_dir = prompt_new_or_existing_version(VERSION_RESULTS_DIR)
    description = prompt_description(version_dir)
    draw_videos = input("draw the filter results into the videos? [y/n]: ").strip().lower() == "y"
    print(CONSOLE_DIVIDER)

    message = batch_run_and_evaluate_filter(version_dir, description, draw_videos)

    # desktop notification, so the end of the run is noticed without watching the console
    subprocess.run(["notify-send", "batch_run_and_evaluate_filter", f"{version_dir.name}: {message}"])


def batch_run_and_evaluate_filter(version_dir, description, draw_videos):
    """running + every evaluation step, no prompts, :return: short message for the notification"""
    run_log = RunLog(version_dir / RUN_LOG_FILE_NAME)
    run_log.write(f"version: {version_dir.name}")
    run_log.write(f"description: {description}")
    run_log.write(f"date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    run_log.write(f"draw videos: {draw_videos}")
    timer = Timer()

    # an error in the filter run stops everything (logged first)
    try:
        batch_run_filter_of_version(version_dir, description)
    except (Exception, SystemExit):
        run_log.write(step_line(FILTER_RUN, "FAILED, nothing else was run"))
        run_log.write(traceback.format_exc())
        subprocess.run(
            ["notify-send", "batch_run_and_evaluate_filter", f"{version_dir.name}: filter run failed"]
        )
        raise
    run_log.write_step_end(step_line(FILTER_RUN, f"finished {timer.check()}"))

    return evaluate_version(version_dir, draw_videos, run_log, timer)


def evaluate_version(version_dir, draw_videos, run_log, timer):
    """every step after the filter run, :return: short message for the notification"""
    steps = EvaluationSteps(version_dir, run_log, timer)

    # postprocessing
    steps.per_recording(POSTPROCESS_FILTER, postprocess_filter_run, requires=[])
    steps.per_recording(POSTPROCESS_GROUND_TRUTH, postprocess_ground_truth_run, requires=[])

    # metrics
    id_counts = steps.per_recording(
        COUNT_SPEAKER_IDS, count_speaker_ids_of_recording, requires=[]
    )
    if id_counts:
        update_report_of_version(version_dir, id_counts)
    steps.per_recording_and_frame(
        COST_MATRIX,
        write_cost_matrix,
        requires=[POSTPROCESS_FILTER, POSTPROCESS_GROUND_TRUTH],
    )
    steps.per_recording_and_frame(
        ERROR_PER_ENTITY, write_error_per_entity_table, requires=[COST_MATRIX]
    )
    steps.of_version(RMSE_TABLE, write_rmse_table_of_version, requires=[ERROR_PER_ENTITY])
    steps.per_recording_and_frame(
        HOTA_PER_ALPHA, write_hota_per_alpha, requires=[COST_MATRIX, ERROR_PER_ENTITY]
    )
    steps.of_version(HOTA_TABLE, write_hota_table_of_version, requires=[HOTA_PER_ALPHA])
    steps.of_version(
        METRICS_SUMMARY,
        write_metrics_summary_of_version,
        requires=[COUNT_SPEAKER_IDS, RMSE_TABLE, HOTA_TABLE],
    )

    # visualization
    steps.per_recording_and_frame(
        PLOT_ERROR_PER_ENTITY,
        plot_error_per_entity,
        requires=[ERROR_PER_ENTITY],
        with_version_name=True,
    )
    steps.per_recording_and_frame(
        PLOT_HOTA_OVER_ALPHA,
        plot_hota_over_alpha_of_recording,
        requires=[HOTA_PER_ALPHA],
        with_version_name=True,
    )
    steps.of_version(PLOT_DETA_VS_ASSA, plot_deta_vs_assa_of_version, requires=[HOTA_TABLE])

    # videos
    if draw_videos:
        steps.per_recording(
            DRAW_VIDEOS, draw_recording, requires=[POSTPROCESS_FILTER], with_progress_bar=True
        )

    return steps.finish()


def count_speaker_ids_of_recording(recording_dir):
    """the id counts of one recording, written into report.csv afterwards (for all recordings at once)"""
    return count_speaker_ids(data_file(recording_dir, FILTER_HISTORY_FILE_NAME))


# ---------------------------------------------------------------------------
# running the steps, keeping track of failed recordings
# ---------------------------------------------------------------------------


class EvaluationSteps:
    """
    runs one step after the other and remembers, per recording, which steps were not done
    (failed or skipped), a step is skipped for a recording if one of its required steps was not done there,
    a step of the whole version is skipped if one of its required steps was not done in any recording
    """

    def __init__(self, version_dir, run_log, timer):
        self.version_dir = version_dir
        self.run_log = run_log
        self.timer = timer
        self.recording_dirs = filter_runs(version_dir)
        # recording name -> names of the steps that failed or were skipped for it
        self.not_done = {recording_dir.name: set() for recording_dir in self.recording_dirs}
        self.not_done_of_version = set()
        # (step, recording name or "version", error text), for the summary at the end
        self.failures = []

    def per_recording(self, step, function, requires, with_progress_bar=False):
        """function(recording_dir), or function(recording_dir, progress_bar_position)"""
        jobs = [
            (recording_dir.name, (recording_dir, position) if with_progress_bar else (recording_dir,))
            for position, recording_dir in enumerate(self.recordings_to_run(step, requires))
        ]
        return self.run_jobs(step, function, jobs, with_progress_bars=with_progress_bar)

    def per_recording_and_frame(self, step, function, requires, with_version_name=False):
        """function(recording_dir, frame_of_reference), or function(version_name, recording_dir, ...)"""
        version_name = (self.version_dir.name,) if with_version_name else ()
        jobs = [
            (recording_dir.name, (*version_name, recording_dir, frame_of_reference))
            for recording_dir in self.recordings_to_run(step, requires)
            for frame_of_reference in PRED_AND_GT_FILES
        ]
        self.run_jobs(step, function, jobs)

    def of_version(self, step, function, requires):
        """function(version_dir), once for all recordings"""
        missing = [
            required
            for required in requires
            if required in self.not_done_of_version
            or any(required in not_done for not_done in self.not_done.values())
        ]
        if missing:
            self.not_done_of_version.add(step)
            self.run_log.write_step_end(
                step_line(step, f"skipped (not done: {', '.join(missing)})")
            )
            return
        try:
            function(self.version_dir)
        except Exception:
            self.not_done_of_version.add(step)
            self.failures.append((step, "version", traceback.format_exc()))
            self.run_log.write(step_line(step, "FAILED"))
        self.run_log.write_step_end(step_line(step, f"finished {self.timer.check()}"))

    def recordings_to_run(self, step, requires):
        """the recordings whose required steps are all done, the others are marked as skipped"""
        recording_dirs = []
        for recording_dir in self.recording_dirs:
            not_done = self.not_done[recording_dir.name]
            if not_done.intersection(requires):
                not_done.add(step)
                self.run_log.write(step_line(step, f"skipped for {recording_dir.name}"))
            else:
                recording_dirs.append(recording_dir)
        return recording_dirs

    def run_jobs(self, step, function, jobs, with_progress_bars=False):
        """
        jobs: [(recording name, arguments)], one process each, all at once,
        :return: {recording name: result} of the jobs that did not fail
        """
        results = {}
        if not jobs:
            self.run_log.write_step_end(step_line(step, "nothing to run"))
            return results
        with ProcessPoolExecutor(
            max_workers=len(jobs),
            # one lock shared by all processes, so their progress bars do not draw over each other
            initializer=tqdm.set_lock,
            initargs=(tqdm.get_lock(),),
        ) as executor:
            running_jobs = [
                (recording_name, executor.submit(function, *arguments))
                for recording_name, arguments in jobs
            ]
        # leaving the with block waits until every process is finished, nothing is printed before,
        # so progress bars are not drawn over
        if with_progress_bars:
            # the cursor is still at the first progress bar, move it below all of them
            print("\n" * len(jobs))
        # same order as jobs
        for recording_name, running in running_jobs:
            try:
                result = running.result()
            except Exception as error:
                self.not_done[recording_name].add(step)
                self.failures.append(
                    (step, recording_name, "".join(traceback.format_exception(error)))
                )
                self.run_log.write(step_line(step, f"FAILED for {recording_name}"))
                continue
            if isinstance(result, str):
                print(result)
            results[recording_name] = result
        self.run_log.write_step_end(step_line(step, f"finished {self.timer.check()}"))
        return results

    def finish(self):
        """summary of the failures, :return: short message for the notification"""
        total_minutes = round((time.time() - self.timer.starting_time) / 60)
        if not self.failures:
            self.run_log.write(f"everything done {self.timer.check()}")
            self.run_log.write(f"total time: {total_minutes} min")
            return "done"
        failed_recordings = sorted({recording for _, recording, _ in self.failures})
        self.run_log.write(
            f"done with failures in: {', '.join(failed_recordings)} {self.timer.check()}"
        )
        self.run_log.write(f"total time: {total_minutes} min")
        for step, recording, error_text in self.failures:
            self.run_log.write(f"\n{step}, {recording}:\n{error_text}")
        return f"done, failed: {', '.join(failed_recordings)}"


def step_line(step, text):
    """step name padded to STEP_NAME_WIDTH, then the text"""
    return f"{step:<{STEP_NAME_WIDTH}}   {text}"


class RunLog:
    """prints every line and appends it to run_log.txt at once, so a crash keeps everything before it"""

    def __init__(self, log_file):
        self.log_file = log_file
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text("")

    def write(self, line):
        print(line)
        with open(self.log_file, "a") as file:
            file.write(f"{line}\n")

    def write_step_end(self, line):
        """empty line, the line, divider, empty line, so the printouts of the steps stay apart"""
        self.write(f"\n{line}{CONSOLE_DIVIDER}")


if __name__ == "__main__":
    main()
