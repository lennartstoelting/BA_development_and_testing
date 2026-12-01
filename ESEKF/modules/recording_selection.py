"""
Finding the recording folders (one folder per recording) and asking the user which one to use.
Shared by the scripts (run_filter.py, run_face_detection.py), which pass in the paths from esekf_config.py.
"""

import sys


def find_recording_dirs(recordings_dir, required_file_name) -> list:
    """all recording folders in recordings_dir that contain the file the calling script needs"""
    if not recordings_dir.is_dir():
        raise FileNotFoundError(f"The directory '{recordings_dir}' does not exist.")

    recording_dirs = sorted(
        directory
        for directory in recordings_dir.iterdir()
        if (directory / required_file_name).is_file()
    )
    if not recording_dirs:
        raise FileNotFoundError(
            f"The directory '{recordings_dir}' contains no recording folders with a '{required_file_name}'."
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

    print(f'\n > "{selected_dir.name}"\n\n ============\n')
    return selected_dir


def prompt_section_length(default_length_seconds=60):
    """section length in seconds from the start of the recording, None = whole recording"""
    answer = input(
        "How long do you want the section to be?\n"
        f"\n 0     - whole recording"
        f"\n Num   - number of seconds"
        f"\n Enter - default {default_length_seconds} s"
        f"\n q     - abort script"
        f"\n\nType any number: "
    )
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
        print("\n > whole recording\n\n ============\n")
        return None
    print(f"\n > first {section_length_seconds} s\n\n ============\n")
    return section_length_seconds


def section_file_name(file_name, section_length_seconds):
    """filter_history.csv + 60 -> filter_history_60s.csv, whole recording (None) keeps the name"""
    if section_length_seconds is None:
        return file_name
    stem, extension = file_name.rsplit(".", 1)
    return f"{stem}_{section_length_seconds}s.{extension}"
