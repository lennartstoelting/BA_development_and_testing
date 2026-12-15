"""
Finding the recording folders (one folder per recording) and the version folders in out/
and asking the user which one to use.
Shared by scripts/single_runs/ and scripts/batch_runs_in_parallel/, which pass in the paths from esekf_config.py.
"""

import sys

CONSOLE_DIVIDER = "\n ============\n"


def find_recording_dirs(recordings_dir, required_file_pattern) -> list:
    """
    all recording folders in recordings_dir that contain the file the calling script needs,
    required_file_pattern is a file name ("imu.csv") or a glob pattern ("face_detections*.csv")
    """
    if not recordings_dir.is_dir():
        raise FileNotFoundError(f"The directory '{recordings_dir}' does not exist.")

    recording_dirs = sorted(
        directory
        for directory in recordings_dir.iterdir()
        if directory.is_dir()
        and any(path.is_file() for path in directory.glob(required_file_pattern))
    )
    if not recording_dirs:
        raise FileNotFoundError(
            f"The directory '{recordings_dir}' contains no recording folders with a '{required_file_pattern}'."
        )
    return recording_dirs


def prompt_recording_selection(recording_dirs):
    print("\nThe following recordings are available:\n")
    for index, directory in enumerate(recording_dirs):
        print(f" {index}     - {directory.name}")
    print(" q     - abort script")
    answer = input("\nPlease select the recording by typing its index: ")

    if answer == "q":
        sys.exit("\naborted script execution\n")

    try:
        selected_dir = recording_dirs[int(answer)]
        print("reading recording:")
    except (ValueError, IndexError):
        selected_dir = recording_dirs[0]
        print("Invalid selection! Defaulting to index 0, reading recording:")

    print(f'\n > "{selected_dir.name}"')
    print(CONSOLE_DIVIDER)
    return selected_dir


def prompt_file_selection(files):
    print("\nThe following files are available:\n")
    for index, file in enumerate(files):
        print(f" {index} - {file.name}")
    print(" q - abort script")
    answer = input("\nPlease select the file by typing its index: ")

    if answer == "q":
        sys.exit("\naborted script execution\n")

    try:
        selected_file = files[int(answer)]
        print("reading file:")
    except (ValueError, IndexError):
        selected_file = files[0]
        print("Invalid selection! Defaulting to index 0, reading file:")

    print(f'\n > "{selected_file.name}"')
    print(CONSOLE_DIVIDER)
    return selected_file


def prompt_section_length(default_length_seconds=60):
    """section length in seconds from the start of the recording, None = whole recording"""
    print(
        "How long do you want the section to be?\n"
        f"\n 0     - whole recording"
        f"\n Num   - number of seconds"
        f"\n Enter - default {default_length_seconds} s"
        f"\n q     - abort script"
    )
    answer = input(f"\nType any number: ")
    if answer == "q":
        sys.exit("\naborted script execution\n")
    if answer == "":
        section_length_seconds = default_length_seconds
    else:
        try:
            section_length_seconds = int(answer)
        except ValueError:
            section_length_seconds = -1
        if section_length_seconds < 0:
            print(f"Invalid input! Defaulting to {default_length_seconds} s")
            section_length_seconds = default_length_seconds

    if section_length_seconds == 0:
        print("\n > whole recording")
        print(CONSOLE_DIVIDER)
        return None
    print(f"\n > first {section_length_seconds} s")
    print(CONSOLE_DIVIDER)
    return section_length_seconds


def section_file_name(file_name, section_length_seconds):
    """imu_history.csv + 60 -> imu_history_60s.csv, whole recording (None) keeps the name"""
    if section_length_seconds is None:
        return file_name
    stem, extension = file_name.rsplit(".", 1)
    return f"{stem}_{section_length_seconds}s.{extension}"


# ---------------------------------------------------------------------------
# versions (out/version results/<version>/, written by the batch scripts)
# ---------------------------------------------------------------------------


def find_version_dirs(version_results_dir):
    """every folder in version_results_dir is a version, none yet if the folder does not exist"""
    if not version_results_dir.is_dir():
        return []
    return sorted(
        directory for directory in version_results_dir.iterdir() if directory.is_dir()
    )


def prompt_new_or_existing_version(version_results_dir):
    """type a new version name or the name of an existing one, the folder is created later"""
    existing_versions = [
        directory.name for directory in find_version_dirs(version_results_dir)
    ]
    print("\nExisting versions:\n")
    for version_name in existing_versions:
        print(f"  {version_name}")
    if not existing_versions:
        print("  (none yet)")
    print("\n q     - abort script")
    version_name = input(
        "\nType a new version name (e.g. v1 increased variance for Q) or an existing one: "
    ).strip()

    if version_name == "q":
        sys.exit("\naborted script execution\n")
    if version_name == "":
        sys.exit(f'\n"{version_name}" can not be used as a version name\n')

    if version_name in existing_versions:
        print(
            f'\n > existing version "{version_name}", files with the same length are overwritten'
        )
    else:
        print(f'\n > new version "{version_name}"')
    print(CONSOLE_DIVIDER)
    return version_results_dir / version_name


def prompt_existing_version(version_results_dir):
    """only existing versions, a new one is created by scripts/batch_runs_in_parallel/batch_run_filter.py"""
    version_dirs = find_version_dirs(version_results_dir)
    if not version_dirs:
        sys.exit(
            "\nno versions yet, run scripts/batch_runs_in_parallel/batch_run_filter.py first\n"
        )

    print("\nThe following versions are available:\n")
    for index, directory in enumerate(version_dirs):
        print(f" {index}     - {directory.name}")
    print(" q     - abort script")
    answer = input("\nPlease select the version by typing its index: ")

    if answer == "q":
        sys.exit("\naborted script execution\n")
    try:
        selected_dir = version_dirs[int(answer)]
    except (ValueError, IndexError):
        sys.exit(f'\n"{answer}" is not a version index\n')

    print(f'\n > "{selected_dir.name}"')
    print(CONSOLE_DIVIDER)
    return selected_dir
