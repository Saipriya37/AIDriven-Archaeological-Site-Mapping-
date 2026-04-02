import streamlit as st
import pandas as pd
from PIL import Image, ExifTags
import io
from typing import Optional

# helper to get gps from exif
def _get_if_exist(data, key):
    return data.get(key)

def _convert_to_degrees(value):
    # convert rational tuples to float degrees
    d = float(value[0][0]) / float(value[0][1])
    m = float(value[1][0]) / float(value[1][1])
    s = float(value[2][0]) / float(value[2][1])
    return d + (m / 60.0) + (s / 3600.0)

def extract_gps_from_exif(pil_img: Image.Image) -> Optional[dict]:
    try:
        info = pil_img._getexif()
        if not info:
            return None
        exif = {ExifTags.TAGS.get(k): v for k, v in info.items() if k in ExifTags.TAGS}
        gps_info = exif.get("GPSInfo")
        if not gps_info:
            return None
        # convert keys
        gps_parsed = {}
        for t in gps_info:
            name = ExifTags.GPSTAGS.get(t, t)
            gps_parsed[name] = gps_info[t]
        if "GPSLatitude" in gps_parsed and "GPSLongitude" in gps_parsed:
            lat = _convert_to_degrees(gps_parsed["GPSLatitude"])
            lon = _convert_to_degrees(gps_parsed["GPSLongitude"])
            if gps_parsed.get("GPSLatitudeRef") in ["S", "south", "SOUTH"]:
                lat = -lat
            if gps_parsed.get("GPSLongitudeRef") in ["W", "west", "WEST"]:
                lon = -lon
            return {"lat": lat, "lon": lon}
    except Exception:
        return None
    return None

st.title("📍 Geo-Mapping")
st.write("Extract GPS from photo EXIF or provide coordinates. Visualize on a map and export coordinates CSV.")

uploaded = st.file_uploader("Upload images (JPG/PNG) with GPS EXIF (optional)", accept_multiple_files=True, type=['jpg','jpeg','png'])
rows = []
if uploaded:
    for f in uploaded:
        try:
            pil = Image.open(io.BytesIO(f.read()))
            coords = extract_gps_from_exif(pil)
            name = getattr(f, "name", "image")
            if coords:
                rows.append({"filename": name, "lat": coords["lat"], "lon": coords["lon"], "source": "EXIF"})
            else:
                rows.append({"filename": name, "lat": None, "lon": None, "source": "no-exif"})
        except Exception as e:
            st.warning(f"Could not read {f.name}: {e}")

# allow manual entry for images with no exif
if rows:
    df = pd.DataFrame(rows)
    st.dataframe(df)

    # let user fill missing coordinates
    if df['lat'].isnull().any():
        st.info("Some images lack GPS EXIF. Enter coordinates manually for those rows (decimal degrees).")
        updated = []
        for i, r in df.iterrows():
            col1, col2, col3 = st.columns([2,2,2])
            with col1:
                st.write(r['filename'])
            with col2:
                lat_in = st.text_input(f"Latitude for {i}", value="" if pd.isna(r['lat']) else str(r['lat']), key=f"lat_{i}")
            with col3:
                lon_in = st.text_input(f"Longitude for {i}", value="" if pd.isna(r['lon']) else str(r['lon']), key=f"lon_{i}")
            updated.append((lat_in, lon_in))

        # update df with manual entries
        for i, (lat_in, lon_in) in enumerate(updated):
            if lat_in and lon_in:
                try:
                    df.at[i, 'lat'] = float(lat_in)
                    df.at[i, 'lon'] = float(lon_in)
                    df.at[i, 'source'] = 'manual'
                except:
                    pass

    # final map
    valid = df.dropna(subset=['lat','lon'])
    if not valid.empty:
        st.subheader("Map of uploaded photos")
        st.map(valid.rename(columns={"lat":"lat","lon":"lon"}))

        csv = valid.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download coordinates CSV", data=csv, file_name="photo_coordinates.csv", mime="text/csv")
    else:
        st.info("No valid coordinates available yet. Add coordinates manually or upload images with GPS EXIF.")
else:
    st.info("No images uploaded yet. You can also paste a CSV of coordinates below (columns: filename, lat, lon).")

csv_file = st.file_uploader("Or upload coordinates CSV", type=['csv'])
if csv_file:
    try:
        df2 = pd.read_csv(csv_file)
        if {'lat','lon'}.issubset(df2.columns):
            st.map(df2[['lat','lon']])
            st.success("CSV plotted.")
        else:
            st.error("CSV must include columns 'lat' and 'lon'.")
    except Exception as e:
        st.error(f"Cannot read CSV: {e}")
