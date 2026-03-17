import os
import csv
import requests
import urllib.request

# --- 상대 경로 설정 (processing_code 폴더 기준) ---
DOWNLOAD_DIR = os.path.join("..", "data", "EZH2_original")
METADATA_FILE = os.path.join(DOWNLOAD_DIR, "metadata.csv")

# 다운로드 조건 설정
TARGET_TF = "EZH2"
ASSEMBLY = "GRCh38"
OUTPUT_TYPE = "IDR thresholded peaks"

# 저장할 폴더 생성 (없으면 자동 생성)
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# ENCODE API 검색 쿼리
base_url = "https://www.encodeproject.org"
search_url = (
    f"{base_url}/search/?type=Experiment"
    f"&target.label={TARGET_TF}"
    f"&assay_title=TF+ChIP-seq"
    f"&status=released"
    f"&format=json"
    f"&limit=all"
)

print(f"🔍 ENCODE API 검색 중... ({TARGET_TF} ChIP-seq)")
response = requests.get(search_url, headers={"Accept": "application/json"})
experiments = response.json().get("@graph", [])
print(f"총 {len(experiments)}개의 실험 데이터를 찾았습니다.\n")

downloaded_cell_lines = set()
metadata_records = [] # CSV에 저장할 데이터 리스트

for exp in experiments:
    biosample = exp.get("biosample_ontology", {}).get("term_name", "Unknown")
    experiment_id = exp.get("accession")
    
    # 이미 처리한 세포주는 스킵
    if biosample in downloaded_cell_lines:
        continue

    # 해당 실험 내의 파일 목록 조회
    files_url = f"{base_url}{exp['@id']}?format=json"
    exp_details = requests.get(files_url, headers={"Accept": "application/json"}).json()
    
    for file_info in exp_details.get("files", []):
        # 조건 매칭: bed narrowPeak + IDR thresholded peaks + GRCh38
        if (file_info.get("file_format") == "bed" and
            file_info.get("file_format_type") == "narrowPeak" and
            file_info.get("output_type") == OUTPUT_TYPE and
            file_info.get("assembly") == ASSEMBLY):
            
            download_url = base_url + file_info.get("href")
            file_accession = file_info.get("accession")
            
            # 파일명은 깔끔하게 Accession 번호로만 지정 (예: ENCFF940MZW.bed.gz)
            file_name = f"{file_accession}.bed.gz"
            file_path = os.path.join(DOWNLOAD_DIR, file_name)
            
            print(f"⬇️ 다운로드 중: {biosample} -> {file_name}")
            urllib.request.urlretrieve(download_url, file_path)
            
            # 메타데이터 기록 추가
            metadata_records.append({
                "Cell_Line": biosample,
                "Experiment_ID": experiment_id,
                "File_Accession": file_accession,
                "File_Name": file_name,
                "Download_URL": download_url
            })
            
            downloaded_cell_lines.add(biosample)
            break # 해당 세포주에 대해 파일 1개를 찾았으므로 다음 실험으로 넘어감

# 메타데이터 CSV 파일로 저장
with open(METADATA_FILE, mode="w", newline="", encoding="utf-8") as csv_file:
    fieldnames = ["Cell_Line", "Experiment_ID", "File_Accession", "File_Name", "Download_URL"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    
    writer.writeheader()
    writer.writerows(metadata_records)

print("\n✅ 모든 다운로드가 완료되었습니다!")
print(f"총 {len(metadata_records)}개의 고유 세포주 데이터를 '{DOWNLOAD_DIR}'에 저장했습니다.")
print(f"매핑 정보는 '{METADATA_FILE}'에서 확인할 수 있습니다.")