import os
import time
import urllib.request

# 0) 설정
domain = "https://apihub.kma.go.kr/api/typ05/api/GK2A/"
lvl = "LE1B"
area = "/KO/" 
authKey = "&authKey=Zs34slbKQyGN-LJWyqMh7w"

# 다운로드 (UTC 기준)
date = "202502080330"  
channels = ["VI005", "NR016"]

# 저장 폴더
base_dir = r"D:\Project"  

# 1) 다운로드 함수
def download_gk2a_one(lvl: str, ch: str, date: str, out_dir: str,
                     max_retries: int = 3, retry_wait: int = 2) -> str:
    os.makedirs(out_dir, exist_ok=True)

    time_str = "data?date=" + date
    url = domain + lvl + "/" + ch + area + time_str + authKey

    filename = os.path.join(out_dir, f"gk2a_ami_{lvl.lower()}_{ch.lower()}_ko_{date}.nc")

    #  스킵
    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        print(f"[SKIP] exists: {filename}")
        return filename

    # 재시도 다운로드
    for attempt in range(1, max_retries + 1):
        try:
            urllib.request.urlretrieve(url, filename)

            # 빈 파일이면 실패 처리
            if os.path.getsize(filename) > 0:
                print(f"[OK] downloaded: {filename}")
                return filename
            else:
                print(f"[WARN] empty file (attempt {attempt}/{max_retries}) -> retry")
                time.sleep(retry_wait)

        except Exception as e:
            print(f"[FAIL] attempt {attempt}/{max_retries} for {ch} {date}: {e}")
            time.sleep(retry_wait)

    raise RuntimeError(f"Download failed after {max_retries} attempts: {ch} {date}")

# 2) 실행
for ch in channels:
    out_dir = os.path.join(base_dir, ch)
    download_gk2a_one(lvl, ch, date, out_dir)


# ======================================================================
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


VI_FILE = r"D:\Project\VI005\gk2a_ami_le1b_vi005_ko_202402080500.nc"
NR_FILE = r"D:\Project\NR016\gk2a_ami_le1b_nr016_ko_202402080500.nc"
LATLON_TXT = r"C:\Users\woriw\Downloads\latlon_ko_2000.txt"

CAND = ["Reflectance", "Ref", "BRF", "Radiance", "image_pixel_values", "data"]

def pick_var(ds):
    for n in CAND:
        if n in ds.data_vars:
            return n
    for v in ds.data_vars:
        if ds[v].ndim in (2, 3):
            return v
    raise ValueError("No suitable image var found.")

def to_physical(da):
    out = da.astype("float32")
    sf = out.attrs.get("scale_factor", None)
    ao = out.attrs.get("add_offset", None)
    if sf is not None:
        out = out * float(sf)
    if ao is not None:
        out = out + float(ao)
    return out

def load_img(path):
    ds = xr.open_dataset(path)
    v = pick_var(ds)
    da = ds[v]
    if da.ndim == 3:
        da = da.isel({da.dims[0]: 0})
    da = to_physical(da)
    arr = da.values
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr

def load_latlon(txt, ny, nx):
    arr = np.loadtxt(txt)
    a0 = arr[:, 0]; a1 = arr[:, 1]

    def looks_lon(x): return np.nanmin(x) > 100 and np.nanmax(x) < 150
    def looks_lat(x): return np.nanmin(x) > 10 and np.nanmax(x) < 60

    if looks_lon(a0) and looks_lat(a1):
        lon = a0.reshape(ny, nx); lat = a1.reshape(ny, nx)
    else:
        lat = a0.reshape(ny, nx); lon = a1.reshape(ny, nx)
    return lat, lon

def downsample_mean(high, target_shape):
    hy, hx = high.shape
    ty, tx = target_shape
    fy, fx = hy // ty, hx // tx
    if fy < 1 or fx < 1 or (hy % ty) != 0 or (hx % tx) != 0:
        raise ValueError(f"Cannot downsample {high.shape} -> {target_shape} by integer factors.")
    return high.reshape(ty, fy, tx, fx).mean(axis=(1, 3))

# 1) 로드
vi = load_img(VI_FILE)
nr = load_img(NR_FILE)

# 2) 격자 맞추기: VI가 더 크면 NR 크기로 평균 다운샘플
if vi.shape != nr.shape:
    if vi.size > nr.size:
        vi = downsample_mean(vi, nr.shape)
    else:
        nr = downsample_mean(nr, vi.shape)

# 3) NDSI
den = vi + nr
ndsi = np.where(den > 0, (vi - nr) / den, np.nan)
ndsi = np.clip(ndsi, -1, 1)

# 4) latlon 적용
ny, nx = ndsi.shape
lat, lon = load_latlon(LATLON_TXT, ny, nx)

# 5) 지도 출력
plt.figure(figsize=(8, 8))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_title("GK2A-AMI NDSI\n2024-02-08 05:00 UTC", fontsize=17, pad=15)
# 해안선
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=1.0)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)
# cmap
vmin, vmax = -1.0, 1.0
pm = ax.pcolormesh(
    lon, lat, ndsi,
    transform=ccrs.PlateCarree(),
    cmap="jet",     
    vmin=vmin, vmax=vmax
)

ax.set_extent([119, 134, 30, 45], crs=ccrs.PlateCarree())
xticks = np.arange(120, 136, 2)
yticks = np.arange(30, 46, 2)
ax.set_xticks(xticks, crs=ccrs.PlateCarree())
ax.set_yticks(yticks, crs=ccrs.PlateCarree())
ax.xaxis.set_major_formatter(LongitudeFormatter(number_format='.0f', degree_symbol='°'))
ax.yaxis.set_major_formatter(LatitudeFormatter(number_format='.0f', degree_symbol='°'))

gl = ax.gridlines(
    crs=ccrs.PlateCarree(),
    draw_labels=False,
    linewidth=0.6,
    color="darkgray",
    alpha=0.6,
    linestyle="--"
)

cbar = plt.colorbar(pm, ax=ax, shrink=0.85, pad=0.1)
cbar.set_label("NDSI")
cbar.set_ticks(np.linspace(-1.0, 1.0, 11))

plt.tight_layout()
plt.show()

# =====================================================================
# 0.4 이상의 NDSI 마스킹
thr = 0.4
mask = (ndsi >= thr)

plt.figure(figsize=(8, 8))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_title(f"NDSI ≥ {thr:.1f}\n2024-02-08 05:00 UTC", fontsize=17, pad=15)

ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=1.0)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)

# True만 색칠
cmap = ListedColormap(["#589adb"])
masked = np.ma.masked_where(~mask, mask.astype(float))

pm = ax.pcolormesh(
    lon, lat, masked,
    transform=ccrs.PlateCarree(),
    cmap=cmap, vmin=0, vmax=1,
)
ax.set_extent([119, 134, 30, 45], crs=ccrs.PlateCarree())

# 위경도 눈금 + 라벨
xticks = np.arange(120, 136, 2)
yticks = np.arange(30, 46, 2)
ax.set_xticks(xticks, crs=ccrs.PlateCarree())
ax.set_yticks(yticks, crs=ccrs.PlateCarree())
ax.xaxis.set_major_formatter(LongitudeFormatter(number_format='.0f', degree_symbol='°'))
ax.yaxis.set_major_formatter(LatitudeFormatter(number_format='.0f', degree_symbol='°'))

ax.gridlines(draw_labels=False, linewidth=0.6, color="gray", alpha=0.5, linestyle="--")

plt.tight_layout()
plt.show()

# =================================================================
from datetime import datetime
import os, urllib.request, time

### CLD 다운
domain  = "https://apihub.kma.go.kr/api/typ05/api/GK2A/"
area    = "/KO/"  
authKey = "Zs34slbKQyGN-LJWyqMh7w" 

# CLD를 받고 싶은 시각
target_times = [datetime(2024, 2, 8, 5, 0)]

levels = {
    "LE2": {
        "base_dir": r"D:\Project",   # CLD 저장할 폴더
        "channels": ["CLD"],         # 제품명
    }
}

for lvl, cfg in levels.items():
    base_dir = cfg["base_dir"]

    for chnal in cfg["channels"]:   

        # 받은 시각을 그대로 사용
        for dt in target_times:
            date = dt.strftime('%Y%m%d%H%M')

            try:
                chnal_dir = os.path.join(base_dir, chnal)
                os.makedirs(chnal_dir, exist_ok=True)

                # URL 구성
                url = f"{domain}{lvl}/{chnal}{area}data?date={date}&authKey={authKey}"

                # 파일명
                filename = os.path.join(
                    chnal_dir,
                    f"gk2a_ami_le2_{chnal}_ela020ge_{date}.nc"
                )

                # 이미 있으면 건너뛰기
                if os.path.exists(filename) and os.path.getsize(filename) > 0:
                    print(f"Already exists: {filename}")
                    continue

                # 다운로드
                urllib.request.urlretrieve(url, filename)
                if os.path.getsize(filename) > 0:
                    print(f"Downloaded {filename}")
                else:
                    print(f"Empty file downloaded: {filename}")

            except Exception as e:
                print(f"Error occurred for {lvl} {chnal} at {date}: {e}")


# =====================================================================
# CLD 기반 구름 제거 (NDSI ≥ 0.4 이후 단계)
CLD_FILE = r"D:\Project\CLD\gk2a_ami_le2_CLD_ela020ge_202402080500.nc"

# CLD 로드
ds_cld = xr.open_dataset(CLD_FILE)
cld = ds_cld["CLD"].values
ds_cld.close()

# float → int flag
cld_int = np.rint(cld).astype(int)

# GK2A CLD flag 해석
# 0: cloud (high confidence)
# 1: cloud (low confidence)
# 2: clear
# 3: probably clear / no test
cloud_mask = np.isin(cld_int, [0, 1])   # True = 구름

# 격자 확인
assert cld_int.shape == ndsi.shape, "CLD와 NDSI 격자 불일치"

# NDSI ≥ 0.4 + 구름 제거
thr = 0.4
snow_mask = (ndsi >= thr)
snow_nocloud = snow_mask & (~cloud_mask)

# 시각화
plt.figure(figsize=(8, 8))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_title(
    "Cloud-Removed NDSI (NDSI ≥ 0.4)\n2024-02-08 05:00 UTC",
    fontsize=17, pad=15
)

ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=1.0)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)

masked = np.ma.masked_where(~snow_nocloud, snow_nocloud.astype(float))
cmap = ListedColormap(["#589adb"])

ax.pcolormesh(
    lon, lat, masked,
    transform=ccrs.PlateCarree(),
    cmap=cmap,
    shading="auto",
    zorder=2
)
ax.set_extent([119, 134, 30, 45], crs=ccrs.PlateCarree())

land = cfeature.NaturalEarthFeature(
    'physical',
    'land',
    '50m',
    facecolor="#c4d8c5",
)
ax.add_feature(land, alpha=0.6, zorder=1)

# 위경도 눈금
xticks = np.arange(120, 136, 2)
yticks = np.arange(30, 46, 2)
ax.set_xticks(xticks, crs=ccrs.PlateCarree())
ax.set_yticks(yticks, crs=ccrs.PlateCarree())
ax.xaxis.set_major_formatter(LongitudeFormatter(number_format='.0f', degree_symbol='°'))
ax.yaxis.set_major_formatter(LatitudeFormatter(number_format='.0f', degree_symbol='°'))

ax.gridlines(draw_labels=False, linewidth=0.6, color="gray", alpha=0.5, linestyle="--")

plt.tight_layout()
plt.show()
