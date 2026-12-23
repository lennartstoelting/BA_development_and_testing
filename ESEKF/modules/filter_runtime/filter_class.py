from dataclasses import dataclass

import numpy as np

from modules.definitions.constants import (
    CALIBRATION_DT,
    GRAVITY_CONSTANT,
    GRAVITY_MATCH_ACCEL_THRESHOLD,
    GRAVITY_MATCH_GYRO_THRESHOLD,
    SPEAKER_CONFIRMATION,
    SPEAKER_REMOVAL,
    g2ms2,
)
from modules.definitions.filter_defs import (
    LEN_DELTA_X_IMU,
    LEN_X_IMU,
    LEN_X_S,
    MeasurementType,
    get_def,
)
from modules.definitions.helper_funcs import normalize_vector
from modules.filter_runtime.face_assignment import assign_faces_to_speakers
from modules.filter_runtime.func_and_matrix_assembly import (
    append_speaker_state_and_covariance,
    build_F,
    build_H,
    build_JQJ_T,
    build_P0,
    build_W,
    evaluate,
    inject_error,
    number_of_speakers,
    predict_measurement,
    predict_nominal_state,
    remove_speaker_state_and_covariance,
    kalman_gain_that_ignores_yaw_correction,
    innovation,
    speaker_block,
)


@dataclass
class SpeakerEntry:
    """metadata of one speaker, the state itself lives in x and P"""

    speaker_id: int  # running number, never reused
    created_time: float  # seconds, same clock as current_time
    last_seen_time: float
    updates_received: int = 0  # face corrections applied to this speaker
    confirmed: bool = False  # True after enough updates, see SPEAKER_CONFIRMATION
    frames_processed_since_created: int = (
        0  # video frames processed since this speaker was added
    )
    frames_since_last_seen: int = (
        0  # video frames without an update, reset to 0 by every update
    )


class Filter:
    def __init__(self, filter_funcs):

        # state
        self.x = None
        self.q_slice = get_def("imu orientation")["slice"]
        self.p_s_slice = get_def("measured speaker position relative to camera")[
            "slice"
        ]
        self.q_s_slice = get_def("measured speaker orientation relative to camera")[
            "slice"
        ]

        # dict of lambdified functions, loaded with func_and_matrix_assembly.load_filter_funcs()
        self.filter_funcs = filter_funcs

        self.P = build_P0(0)

        self.start_time = None
        self.previous_time = None
        self.current_time = None
        self.elapsed_time = None

        self.calibration_complete = False
        self.imu_sample_freq = None  # measured during calibration
        self.accel_calibration_buffer = []
        self.gyro_calibration_buffer = []

        self.imu_history = []  # one row per imu sample, imu state only
        self.filter_history = []  # one block of rows per video frame, full state

        self.velocity_correction_log = []  # one row per imu sample that passed the gravity gate (dry run, nothing corrected yet)

        # speaker registry: index in this list = index of the speaker block in x and P
        self._speakers = []
        self._next_speaker_id = 0

    # ---------------------------------------------------------------------------
    # speaker registry
    # ---------------------------------------------------------------------------

    @property
    def speakers(self):
        """read only view of the registry, change it only with the methods below"""
        return tuple(self._speakers)

    def add_speaker(self, face):
        """
        new speaker from one detected face: camera -> world with face_cam_to_world,
        then appended to x, P and the registry at the same time,
        velocity starts at zero, P gets a new 9x9 block without cross covariances
        """
        speaker_pose_global = evaluate(
            self.filter_funcs,
            "face_cam_to_world",
            x_imu=self.x[:LEN_X_IMU],
            y_face=face.measurement_vector(),
        ).flatten()  # [p_s; q_s], world frame

        x_s_init = np.zeros(LEN_X_S)
        x_s_init[get_def("speaker position")["slice"]] = speaker_pose_global[
            self.p_s_slice
        ]
        x_s_init[get_def("speaker orientation")["slice"]] = normalize_vector(
            speaker_pose_global[self.q_s_slice]
        )

        self.x, self.P = append_speaker_state_and_covariance(self.x, x_s_init, self.P)

        self._speakers.append(
            SpeakerEntry(
                speaker_id=self._next_speaker_id,
                created_time=self.current_time,
                last_seen_time=self.current_time,
            )
        )
        self._next_speaker_id += 1
        return len(self._speakers) - 1  # index of the new speaker

    def remove_speaker(self, speaker_index):
        """
        removes a speaker from x, P and the registry at the same time,
        speakers behind it move one index forward (speaker_id stays the same)
        """
        self.x, self.P = remove_speaker_state_and_covariance(
            self.x, self.P, speaker_index
        )
        del self._speakers[speaker_index]

    def _mark_speaker_seen(self, speaker_index):
        entry = self._speakers[speaker_index]
        entry.last_seen_time = self.current_time
        entry.frames_since_last_seen = 0
        entry.updates_received += 1
        if entry.updates_received >= SPEAKER_CONFIRMATION["required updates"]:
            entry.confirmed = True

    # ---------------------------------------------------------------------------
    # processing one sample at a time
    # ---------------------------------------------------------------------------

    def process_imu_sample(
        self, data_row, imu_timestamp_ns, calibration_dt=CALIBRATION_DT
    ):
        """
        one imu row: calibration, or prediction and (if the accel matches gravity) gravity correction
        imu_timestamp_ns: timestamp of the imu sample as int, passed separately because
        data_row (pandas row with float columns) holds it as a float with ~256 ns rounding
        """
        # prepare all inputs
        timestamp = imu_timestamp_ns / 1e9

        # fmt: off
        accel_in_g = np.array([data_row[f"acceleration {i} [g]"] for i in ["x", "y", "z"]])
        accel_in_m_ss = g2ms2(accel_in_g)

        gyro_in_deg_s = np.array([data_row[f"gyro {i} [deg/s]"] for i in ["x", "y", "z"]])
        gyro_in_rad_s = np.deg2rad(gyro_in_deg_s)
        # fmt: on

        accel_matches_gravity, accel_norm, gyro_norm = (
            self._accel_magnitude_matches_gravity(accel_in_m_ss, gyro_in_rad_s)
        )

        if not self.start_time:
            self.start_time = timestamp  # only for very first sample

        self.current_time = timestamp
        self.elapsed_time = self.current_time - self.start_time

        if not self.calibration_complete:
            self._calibration_step(accel_in_g, gyro_in_rad_s, calibration_dt)
        else:
            dt = self.current_time - self.previous_time

            self._prediction_step(accel_in_m_ss, gyro_in_rad_s, dt)

            if accel_matches_gravity:
                self._correction_step(MeasurementType.GRAVITY, accel_in_m_ss)

                # dry run: what the velocity correction would get, only logged, the state stays untouched
                mean_velocity, kappa, alpha = self._weighted_average_of_velocities()
                self.velocity_correction_log.append(
                    [
                        len(self.imu_history),  # row of this sample in the imu history, logged right below
                        imu_timestamp_ns,
                        self.elapsed_time,
                        *mean_velocity,
                        kappa,
                        alpha,
                    ]
                )

        self._log_imu_state_110Hz(
            imu_timestamp_ns,
            data_row,
            accel_in_m_ss,
            gyro_in_rad_s,
            accel_norm,
            gyro_norm,
        )

        self.previous_time = self.current_time

    def process_face_measurement(self, faces, frame_timestamp_ns):
        """
        one video frame: face corrections (incl. assignment) on the current a priori state,
        i.e. the state predicted to the last imu sample before the frame, no extra prediction
        to the frame timestamp (simplification, dt <= ~9 ms at ~110 Hz imu)
        faces: detected faces (list of Face) of the frame, [] if the frame has no faces
        frame_timestamp_ns: timestamp of the frame (.time file), only used for the filter history
        """

        if faces:
            measured_positions = np.array([face.position for face in faces])
            predicted_positions = np.array(
                [
                    predict_measurement(
                        self.filter_funcs, MeasurementType.FACE, self.x, speaker_index
                    )[self.p_s_slice]
                    for speaker_index in range(len(self._speakers))
                ]
            ).reshape(-1, 3)
            pairs = assign_faces_to_speakers(measured_positions, predicted_positions)

            for face_index, speaker_index in pairs:
                self._correction_step(
                    MeasurementType.FACE,
                    faces[face_index].measurement_vector(),
                    speaker_index,
                )

            # unpaired faces become new speakers, after the corrections (imu pose already updated)
            paired_face_indices = {face_index for face_index, _ in pairs}
            for face_index, face in enumerate(faces):
                if face_index not in paired_face_indices:
                    self.add_speaker(face)

        # every speaker known before this frame had one more chance to be detected
        for entry in self._speakers:
            entry.frames_since_last_seen += 1
            entry.frames_processed_since_created += 1

        # removed are tentative speakers that were not confirmed in time and confirmed speakers that
        # were not seen for a long time or are too far away, from back to front so the indices stay valid
        imu_position = self.x[get_def("imu position")["slice"]]
        number_of_confirmed_speakers = sum(entry.confirmed for entry in self._speakers)
        for speaker_index in reversed(range(len(self._speakers))):
            entry = self._speakers[speaker_index]
            not_confirmed_in_time = (
                not entry.confirmed
                and entry.frames_processed_since_created
                >= SPEAKER_CONFIRMATION["within frames"]
            )
            unseen_too_long = entry.frames_since_last_seen >= SPEAKER_REMOVAL[
                "unseen frames"
            ](number_of_confirmed_speakers)
            speaker_position = speaker_block(self.x, speaker_index)[
                get_def("speaker position")["slice"]
            ]
            too_far_away = (
                np.linalg.norm(speaker_position - imu_position)
                > SPEAKER_REMOVAL["max distance"]
            )
            if not_confirmed_in_time or unseen_too_long or too_far_away:
                self.remove_speaker(speaker_index)

        self._log_full_state_30Hz(frame_timestamp_ns)

    def _log_full_state_30Hz(self, frame_timestamp_ns):
        """
        imu and all speakers after one video frame, one row each:
        [timestamp_ns, elapsed_time, state_part, speaker_id, *state], the speaker state
        (p_s, v_s, q_s) fills the first LEN_X_S state columns, the bias columns stay empty (nan)
        """
        frame_elapsed_time = frame_timestamp_ns / 1e9 - self.start_time
        self.filter_history.append(
            [frame_timestamp_ns, frame_elapsed_time, "imu", None, *self.x[:LEN_X_IMU]]
        )
        for speaker_index, entry in enumerate(self._speakers):
            speaker_state = speaker_block(self.x, speaker_index)
            self.filter_history.append(
                [
                    frame_timestamp_ns,
                    frame_elapsed_time,
                    "speaker" if entry.confirmed else "speaker (tentative)",
                    entry.speaker_id,
                    *speaker_state,
                    *[np.nan] * (LEN_X_IMU - LEN_X_S),
                ]
            )

    def _log_imu_state_110Hz(
        self,
        imu_timestamp_ns,
        data_row,
        accel_in_m_ss,
        gyro_in_rad_s,
        accel_norm,
        gyro_norm,
    ):
        """
        imu state after one imu sample, one row:
        [timestamp_ns, elapsed_time, *x_imu, *accel, *gyro, accel_norm, accel threshold,
        gyro_norm, gyro threshold, log det of the imu block of P, neon roll, pitch, yaw],
        speakers are only in the filter history (_log_full_state_30Hz)
        the int timestamp stays outside of np.hstack, the float array would round it
        """
        imu_P_log_det = np.linalg.slogdet(self.P[:LEN_DELTA_X_IMU, :LEN_DELTA_X_IMU])[1]
        neon_orientation_estimate = [
            data_row["roll [deg]"],
            data_row["pitch [deg]"],
            data_row["yaw [deg]"],
        ]
        values = np.hstack(
            [
                self.x[:LEN_X_IMU],
                accel_in_m_ss,
                gyro_in_rad_s,
                accel_norm,
                GRAVITY_MATCH_ACCEL_THRESHOLD,
                gyro_norm,
                GRAVITY_MATCH_GYRO_THRESHOLD,
                imu_P_log_det,
                neon_orientation_estimate,
            ]
        )
        self.imu_history.append([imu_timestamp_ns, self.elapsed_time, *values])

    # ---------------------------------------------------------------------------
    # calibration
    # ---------------------------------------------------------------------------

    def _calibration_step(self, accel_in_g, gyro_in_rad_s, calibration_dt):
        self.accel_calibration_buffer.append(accel_in_g)
        self.gyro_calibration_buffer.append(gyro_in_rad_s)

        # placeholder array full of zeros except for where the quaternion need a one in the scalar
        self.x = np.eye(get_def("imu nominal state")["len"])[6]

        if self.elapsed_time < calibration_dt:
            # keep calibarting if we are not over the calibration time window
            return

        self._initialize_state_x()

        # sample frequency from the timestamps: N samples in the buffer span N - 1 intervals
        self.imu_sample_freq = (
            len(self.accel_calibration_buffer) - 1
        ) / self.elapsed_time
        # print(
        #     f"imu sample frequency measured during calibration: {self.imu_sample_freq:.1f} Hz"
        # )

        self.calibration_complete = True

        self.accel_calibration_buffer = []
        self.gyro_calibration_buffer = []

    def _initialize_state_x(self):
        accel_mean = np.mean(np.array(self.accel_calibration_buffer), axis=0)
        accel_mean_normalized = normalize_vector(accel_mean)
        gyro_mean = np.mean(np.array(self.gyro_calibration_buffer), axis=0)

        # orientation
        gravity_in_g = np.array([0.0, 0.0, 1.0])
        qw_init = 1.0 + np.dot(accel_mean_normalized, gravity_in_g)
        qx_init, qy_init, qz_init = np.cross(accel_mean_normalized, gravity_in_g)

        q_init = normalize_vector([qw_init, qx_init, qy_init, qz_init])

        # accel bias
        # subtract what pure gravity should look like (1g) to be left with bias
        accel_mean_without_gravity = accel_mean - accel_mean_normalized
        # g to m/s^2 conversion
        a_b_init = accel_mean_without_gravity * GRAVITY_CONSTANT

        # gyro bias
        omega_b_init = gyro_mean

        self.x = np.zeros(get_def("imu nominal state")["len"])
        # position and velocity start out at zero
        self.x[self.q_slice] = q_init
        self.x[get_def("imu accel bias")["slice"]] = a_b_init
        self.x[get_def("imu gyro bias")["slice"]] = omega_b_init

    # ---------------------------------------------------------------------------
    # prediction
    # ---------------------------------------------------------------------------

    def _prediction_step(self, a_tilde, omega_tilde, dt):
        u = np.concatenate([a_tilde, omega_tilde])

        F = build_F(self.filter_funcs, self.x, u, dt)
        self.x = predict_nominal_state(
            self.filter_funcs, self.x, u, dt
        )  # quaternions normalized

        JQJ_T = build_JQJ_T(
            self.filter_funcs, number_of_speakers(self.x), self.imu_sample_freq
        )
        self.P = F @ self.P @ F.T + JQJ_T

    # ---------------------------------------------------------------------------
    # correction
    # ---------------------------------------------------------------------------

    def _accel_magnitude_matches_gravity(self, accel_in_m_ss, gyro_in_rad_s):
        """does the accelerometer seem to measure nothing but gravity (no linear acceleration)?
        moving with constant velocity is fine, only then the gravity update is valid
        - the accel norm has to be close to g (blind to small horizontal accelerations, ||g + a_h|| ~ g + a_h^2 / 2g)
        - the gyro norm has to be small, as a proxy: head rotations mostly come with linear acceleration
        """
        accel_absolute = np.absolute(np.linalg.norm(accel_in_m_ss) - GRAVITY_CONSTANT)
        accel_norm_matches_gravity = accel_absolute < GRAVITY_MATCH_ACCEL_THRESHOLD

        gyro_absolute = np.linalg.norm(gyro_in_rad_s)
        gyro_rate_small = gyro_absolute < GRAVITY_MATCH_GYRO_THRESHOLD

        accel_matches_gravity = accel_norm_matches_gravity and gyro_rate_small
        # if accel_matches_gravity:
        #     print(f"accel seems to match gravity with these values:")
        #     print(f"accel (m/s^2): {accel_in_m_ss}; gyro (rad/s): {gyro_in_rad_s}")

        return (
            accel_matches_gravity,
            accel_absolute,
            gyro_absolute,
        )

    def _weighted_average_of_velocities(self):
        """
        weighted mean velocity of imu and confirmed speakers around the imu (rbf kernel over the distance),
        plus how aligned all velocities are (kappa) and how much to trust it given the speakers (alpha)
        """
        RBF_SIGMA_IN_M = (
            2.0  # sigma: weight drops to ~0.61 at sigma and ~0.14 at 2 sigma distance
        )
        IMU_WEIGHT = 0.3  # w_imu: weight of the imu itself in the mean (1 = like a speaker right next to it)
        TRUST_WITHOUT_SPEAKERS = 0.1  # alpha_0: alpha(S) when no speaker is near
        EFFECTIVE_SPEAKERS_FOR_63_PERCENT_TRUST = (
            1.0  # S_0: saturation scale of alpha(S)
        )
        MIN_KAPPA = 0.01  # lower border of kappa, so the noise W = ... / kappa never divides by zero

        imu_position = self.x[get_def("imu position")["slice"]]
        imu_velocity = self.x[get_def("imu velocity")["slice"]]

        # one weight w_j and one velocity v_s_j per confirmed speaker
        # (tentative speakers start with zero velocity and would pull the mean towards zero)
        speaker_weights = []
        speaker_velocities = []
        for speaker_index, entry in enumerate(self._speakers):
            if not entry.confirmed:
                continue
            speaker_state = speaker_block(self.x, speaker_index)
            speaker_position = speaker_state[get_def("speaker position")["slice"]]
            distance = np.linalg.norm(speaker_position - imu_position)
            speaker_weights.append(np.exp(-(distance**2) / (2 * RBF_SIGMA_IN_M**2)))
            speaker_velocities.append(
                speaker_state[get_def("speaker velocity")["slice"]]
            )
        speaker_weights = np.array(speaker_weights)  # shape (N,)
        speaker_velocities = np.array(speaker_velocities).reshape(-1, 3)  # shape (N, 3)

        # S: number of speakers, but each one counts between 0 and 1 depending on its distance
        effective_speaker_count = np.sum(speaker_weights)

        # \bar v = (w_imu v + sum_j w_j v_s_j) / (w_imu + S)
        weighted_velocity_sum = (
            IMU_WEIGHT * imu_velocity + speaker_weights @ speaker_velocities
        )
        mean_velocity = weighted_velocity_sum / (IMU_WEIGHT + effective_speaker_count)

        # kappa = ||sum of weighted velocities|| / sum of weighted velocity lengths, 1 = all aligned, 0 = cancel out
        weighted_velocity_lengths = IMU_WEIGHT * np.linalg.norm(
            imu_velocity
        ) + speaker_weights @ np.linalg.norm(speaker_velocities, axis=1)
        if weighted_velocity_lengths > 0:
            kappa = np.linalg.norm(weighted_velocity_sum) / weighted_velocity_lengths
        else:
            kappa = 0.0  # all velocities exactly zero, nothing to align
        kappa = max(kappa, MIN_KAPPA)

        # alpha(S) = alpha_0 + (1 - alpha_0) (1 - exp(-S / S_0))
        alpha = TRUST_WITHOUT_SPEAKERS + (1 - TRUST_WITHOUT_SPEAKERS) * (
            1
            - np.exp(-effective_speaker_count / EFFECTIVE_SPEAKERS_FOR_63_PERCENT_TRUST)
        )

        return mean_velocity, kappa, alpha

    def _correction_step(self, measurement_type, y, speaker_index=None):
        # print(f"det of P before correction step {np.linalg.det(self.P)}")

        h = predict_measurement(
            self.filter_funcs, measurement_type, self.x, speaker_index
        )
        H = build_H(self.filter_funcs, measurement_type, self.x, speaker_index)
        W = build_W(measurement_type)

        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + W)
        if measurement_type == MeasurementType.GRAVITY:
            K = kalman_gain_that_ignores_yaw_correction(K, self.x)
        delta_x = K @ innovation(measurement_type, y, h)

        # # lesbarer print von delta_x
        # print("delta x = K * (h(x) - g^h):")
        # for comp in get_def("imu error state")["components"]:
        #     print(
        #         f"{comp['name']}:\n{np.array2string(delta_x[comp['slice']], precision=3)}"
        #     )

        self.x = inject_error(self.filter_funcs, self.x, delta_x)

        # standard form
        # self.P = (np.eye(15) - K @ H) @ self.P

        I_KH = np.eye(len(delta_x)) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ W @ K.T
        self.P = (self.P + self.P.T) / 2

        if measurement_type == MeasurementType.FACE:
            self._mark_speaker_seen(speaker_index)
        # print(f"det of P after correction step {np.linalg.det(self.P)}\n")
