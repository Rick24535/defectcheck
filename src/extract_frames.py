import cv2
import logging
from pathlib import Path

import core

logger = logging.getLogger(__name__)

# Konfigurasi logging untuk mencatat jejak eksekusi dan error sistem
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)


def extract_video_frames(
    source_video_path: str, destination_folder: str, total_frames_needed: int = 30
) -> tuple:
    """
    Fungsi ini bertugas membuka file video, menghitung total durasi frame,
    lalu mengambil potongan gambar secara merata dari awal hingga akhir putaran video.
    Hasilnya akan langsung disimpan ke dalam hard drive fisik.
    Mengekstrak frame citra secara periodik dan terdistribusi merata dari berkas video input,
    kemudian menyimpannya ke direktori target yang ditentukan.
    """
    base_dir = Path(__file__).resolve().parent.parent
    video_file_path = Path(source_video_path).resolve()
    output_dir_path = Path(destination_folder).resolve()
    extracted_files = []

    try:
        output_dir_path.relative_to(base_dir)
    except (ValueError, Exception):
        logger.error(f"Path tujuan tidak diizinkan di luar workspace: {output_dir_path}")
        return False, []

    if not video_file_path.exists() or not video_file_path.is_file():
        logger.error(f"File video tidak ditemukan di rute: {video_file_path}")
        return False, []

    try:
        output_dir_path.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        logger.error(
            f"Akses sistem ditolak: Tidak dapat membuat direktori di {output_dir_path}"
        )
        return False, []

    video_capture = cv2.VideoCapture(str(video_file_path))

    if not video_capture.isOpened():
        logger.error(f"Gagal memuat struktur video: {video_file_path}")
        return False, []

    try:
        total_frames_in_video = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames_in_video <= 0:
            logger.error(
                "Video terdeteksi kosong atau tidak memiliki frame yang valid."
            )
            return False, []

        frame_interval = max(1, total_frames_in_video // total_frames_needed)

        extracted_count = 0
        safe_video_name = video_file_path.stem.replace(" ", "_")
        target_indices = {
            i * frame_interval
            for i in range(total_frames_needed)
            if i * frame_interval < total_frames_in_video
        }
        max_target_index = max(target_indices) if target_indices else -1
        frame_idx = 0

        # Baca frame secara sekuensial dengan grab() dan hanya decode warna (retrieve) di indeks target
        while frame_idx <= max_target_index:
            if not video_capture.grab():
                break
            if frame_idx in target_indices:
                success, frame_data = video_capture.retrieve()
                if not success or frame_data is None:
                    logger.warning(
                        f"Gagal membaca frame pada indeks {frame_idx}. Melanjutkan ke frame berikutnya..."
                    )
                else:
                    output_filename = f"{safe_video_name}_frame_{extracted_count:03d}.jpg"
                    output_file_path = output_dir_path / output_filename
                    if core.save_normalized_image(
                        frame_data, output_file_path, max_dim=1280, jpeg_quality=85
                    ):
                        extracted_files.append(str(output_file_path.as_posix()))
                        extracted_count += 1
            frame_idx += 1

        logger.info(
            f"Proses ekstraksi selesai. Total {extracted_count} frame citra berhasil diekstraksi dan disimpan."
        )
        return True, extracted_files

    except Exception as execution_error:
        logger.error(f"Terjadi interupsi sistem yang tidak terduga: {execution_error}")
        logger.error(f"Terjadi kegagalan proses ekstraksi frame: {execution_error}")
        return False, []

    finally:
        video_capture.release()


if __name__ == "__main__":
    TARGET_VIDEO_NAME = "20260719_234520.mp4"

    base_working_directory = Path(__file__).resolve().parent.parent
    input_video_directory = base_working_directory / "storage" / "uploads"
    output_image_directory = base_working_directory / "storage" / "outputs"

    if not input_video_directory.exists():
        logger.error(
            f"Direktori sumber video '{input_video_directory.name}' tidak ditemukan."
        )
    else:
        safe_video_name = Path(TARGET_VIDEO_NAME).stem
        target_video_file = input_video_directory / f"{safe_video_name}.mp4"

        if not target_video_file.exists():
            logger.error(
                f"Berkas video '{target_video_file.name}' tidak ditemukan di '{input_video_directory.name}'."
            )
        else:
            target_folder_name = target_video_file.stem
            specific_output_path = output_image_directory / target_folder_name

            logger.info(
                f"Memulai proses ekstraksi frame dari: {target_video_file.name}"
            )

            extract_video_frames(
                source_video_path=str(target_video_file),
                destination_folder=str(specific_output_path),
                total_frames_needed=30,
            )

            logger.info(
                f"Proses ekstraksi frame selesai. Direktori output: "
                f"'{output_image_directory.name}/{target_folder_name}'."
            )
