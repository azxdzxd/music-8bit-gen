import csv
import os
import librosa
import numpy as np
import scipy.signal
import soundfile as sf


def format_fractional_time(total_seconds):
    """초 단위를 'x + y/12초' 문자열 형태로 변환합니다."""
    x = int(total_seconds)
    fractional = total_seconds - x
    y = int(np.round(fractional * 12))
    if y == 12:
        x += 1
        y = 0
    return f"{x} + {y}/12s"


def reconstruct_with_full_options(
    audio_path,
    output_audio_path,
    output_csv_path,
    num_initial_candidates=5,  # [추가] 1차로 수집할 최초 피크 후보 개수
    num_peaks=2,               # 최종 선택하여 연주할 피크(화음) 개수
    use_staccato=True,          # True면 앞 1/24초 스타카토, False면 1/12초 지속 재생
    min_distance_semitones=1.0,
):
    """지정한 조건들에 맞춰 오디오 스펙트로그램을 분석하고 사각파로 합성합니다.

    지속음 판정 기준은 0.5 반음입니다.
    """
    audio_path = os.path.expanduser(audio_path)
    output_audio_path = os.path.expanduser(output_audio_path)
    output_csv_path = os.path.expanduser(output_csv_path)

    target_hop = 512
    target_sr = 138*512

    print("1단계: 오디오 파일 로드 및 STFT 분석 중...")
    y, sr = librosa.load(audio_path, sr=target_sr)

    n_fft = 2048
    stft_result = librosa.stft(y, n_fft=n_fft, hop_length=target_hop)
    amplitude_spec = np.abs(stft_result)

    num_frequencies, num_frames = stft_result.shape
    frequencies = librosa.fft_frequencies(sr=target_sr, n_fft=n_fft)

    # 최종 합성할 전체 오디오 시간축 배열 생성
    total_samples = (num_frames - 1) * target_hop + n_fft
    y_square_reconstructed = np.zeros(total_samples)

    csv_rows = []

    # 직전 프레임의 정밀 미디 음고들을 저장할 리스트
    prev_continuous_midis = [None] * num_peaks

    staccato_status = "ON (앞 1/24초 재생)" if use_staccato else "OFF (1/12초 연속 재생)"
    print(f"2단계: 최초 후보 {num_initial_candidates}개 중 최종 {num_peaks}개 피크 선별 중...")
    print(f"       스타카토 옵션: [{staccato_status}]")

    for i in range(num_frames):
        current_time = i * (15/138)
        time_str = format_fractional_time(current_time)

        frame_amplitude = amplitude_spec[:, i].copy()

        # 110Hz 미만 및 3520Hz 초과 주파수 대역 제외
        out_of_bounds_indices = np.where(
            (frequencies < 110) | (frequencies > 7040)
        )
        frame_amplitude[out_of_bounds_indices] = 0.0

        sorted_indices = np.argsort(frame_amplitude)[::-1]
        valid_peaks = [
            idx for idx in sorted_indices if frame_amplitude[idx] > 0.005
        ]

        # 동일 프레임 내 최소 반음 간격 제한 필터
        filtered_candidates = []
        
        # [수정 핵심] 사용자가 지정한 최초 후보 개수(num_initial_candidates)에 맞게 중복 방지 후보군 수집 제한을 유연화
        for idx in valid_peaks:
            if len(filtered_candidates) >= num_initial_candidates:
                break

            current_hz = frequencies[idx]
            current_midi = librosa.hz_to_midi(current_hz)

            too_close = False
            for selected_idx in filtered_candidates:
                selected_hz = frequencies[selected_idx]
                selected_midi = librosa.hz_to_midi(selected_hz)

                if abs(selected_midi - current_midi) < min_distance_semitones:
                    too_close = True
                    break

            if not too_close:
                filtered_candidates.append(idx)

        # 1차 통과한 filtered_candidates 중 주파수가 가장 높은 순서대로 최종 num_peaks 개수만큼 선택
        final_highest = sorted(
            filtered_candidates, key=lambda idx: frequencies[idx], reverse=True
        )[:num_peaks]

        # 낮은 음 -> 높은 음 순서 배치 (악보 정렬 기준)
        final_sorted = sorted(final_highest, key=lambda idx: frequencies[idx])

        start_sample = i * target_hop
        end_sample = start_sample + n_fft

        t_frame = np.arange(n_fft) / target_sr
        fixed_amplitude = 1.0

        # 스타카토 옵션별 볼륨 게이트 할당
        custom_gate = np.zeros(n_fft)
        if use_staccato:
            play_samples_half = target_hop // 2
            custom_gate[:play_samples_half] = 1.0
        else:
            custom_gate[:target_hop] = 1.0

        current_frame_midis = [None] * num_peaks
        frame_csv_data = []

        for rank in range(num_peaks):
            p_hz, p_note, p_amp, csv_note = "-", "-", 0.0, "-"

            if rank < len(final_sorted):
                idx = int(final_sorted[rank])
                orig_hz = float(frequencies[idx])
                p_amp = round(float(frame_amplitude[idx]), 5)

                if orig_hz > 0:
                    continuous_midi = librosa.hz_to_midi(orig_hz)
                    current_frame_midis[rank] = continuous_midi

                    quantized_midi = int(np.round(continuous_midi))
                    p_hz = round(float(librosa.midi_to_hz(quantized_midi)), 2)
                    p_note = librosa.hz_to_note(p_hz)
                    csv_note = p_note

                    # 0.5 반음 미만 연속 지속음 판정 조건 검사
                    is_same_note = False
                    if prev_continuous_midis[rank] is not None:
                        if (
                            abs(continuous_midi - prev_continuous_midis[rank])
                            < 0.25
                        ):
                            is_same_note = True

                    # 새 음정일 때만 사각파 파형 합성
                    if True:#not is_same_note:
                        y_square_reconstructed[start_sample:end_sample] += (
                            scipy.signal.square(2 * np.pi * p_hz * t_frame)
                            * fixed_amplitude
                            * custom_gate
                        )
                    else:
                        csv_note = f"{p_note}(소거)"

            frame_csv_data.extend([p_hz, csv_note, p_amp])

        prev_continuous_midis = current_frame_midis
        csv_rows.append([time_str, round(current_time, 4)] + frame_csv_data)

    # 3단계: 가변 헤더 구조에 맞춘 CSV 동적 작성
    print(f"3단계: CSV 파일 작성 중 -> {output_csv_path}")
    csv_headers = ["시간 (x+y/12)", "실제 시간 (초)"]
    for r in range(1, num_peaks + 1):
        csv_headers.extend([
            f"피크{r} 주파수 (Hz)",
            f"피크{r} 음이름",
            f"피크{r} 원본진폭",
        ])

    with open(output_csv_path, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        writer.writerows(csv_rows)

    print("4단계: 합성 오디오 신호 정규화 중...")
    if len(y_square_reconstructed) > 0:
        max_val = np.max(np.abs(y_square_reconstructed))
        if max_val > 0:
            y_square_reconstructed = y_square_reconstructed / max_val

    print(f"5단계: 최종 가변식 사각파 오디오 파일 저장 완료 -> {output_audio_path}")
    sf.write(output_audio_path, y_square_reconstructed, target_sr)
    print("모든 커스텀 파라미터 빌드가 성공적으로 끝났습니다!")


if __name__ == "__main__":
    input_mp3 = "/home/azxd/I.mp3"
    output_wav = "/home/azxd/O.wav"
    output_csv = "/home/azxd/O.csv"

    # 파라미터 조작 가이드:
    # - num_initial_candidates: 소리가 큰 순서대로 1차 필터링할 최초 피크 후보 개수 (기존 고정값 5에서 커스텀 가능)
    # - num_peaks: 그 후보들 중에서 최종 주파수가 가장 높은 순으로 걸러 연주할 개수 (num_initial_candidates 이하로 설정 권장)
    # - use_staccato: True (톡톡 끊어침) / False (길고 부드럽게 이어짐)
    reconstruct_with_full_options(
        input_mp3,
        output_wav,
        output_csv,
        num_initial_candidates=5,
        num_peaks=2,
        use_staccato=True,
        min_distance_semitones=1.0,
    )

