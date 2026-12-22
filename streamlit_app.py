import base64, gc, hashlib, io
from html import escape
from pathlib import Path
import altair as alt
import matplotlib
import numpy as np, pandas as pd, streamlit as st, torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from info import INFO
from model import build, gradcam, EVAL_TF

NAMA = {"mobilenet_v3": "MobileNetV3", "resnet50": "ResNet50"}
R = Path("results")
st.set_page_config(page_title="Diagnosis Daun Mangga", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@48,400,0,0&display=block');
.ms{font-family:'Material Symbols Rounded' !important;font-weight:400;font-style:normal;color:#1F6B43;white-space:nowrap;-webkit-font-smoothing:antialiased}
.kepala .ms.daun{color:#FFE08F}
.judul-sisi span.ms{font-size:3.4rem}
.block-container{max-width:1100px;padding-top:3rem}
.stApp{background:linear-gradient(135deg,#CDE8B5 0%,#F3EFA8 50%,#FFD08A 100%) fixed}
header[data-testid="stHeader"]{background:transparent}
.kartu{border-radius:10px;padding:1rem 1.2rem;margin-bottom:.8rem;min-height:12rem;background:rgba(255,255,255,.65);border-top:5px solid #1F6B43;color:#17251C}
.ikon{display:inline-block;font-size:2.2rem;line-height:1.2;margin-bottom:.3rem}
.kartu{transition:transform .2s}
.kartu:hover{transform:translateY(-4px)}
.kartu:hover .ikon{animation:goyang .6s ease-in-out infinite}
@keyframes goyang{0%,100%{transform:rotate(0)}25%{transform:rotate(-18deg) scale(1.15)}75%{transform:rotate(18deg) scale(1.15)}}
.kartu b{color:#14432A;display:block;font:700 1.15rem Georgia,serif;margin-bottom:.3rem}
h1,h2,h3{font-family:Georgia,serif}
.kepala{background:linear-gradient(115deg,#0F3D27 0%,#2F6B3A 45%,#9AA62F 75%,#F0A62A 100%);color:#fff;padding:2rem 2rem 1.4rem;border-radius:10px}
.kepala h1{color:#fff;margin:0;padding:0}
.angka{display:flex;flex-wrap:wrap;gap:2.5rem;margin-top:1.2rem;border-top:1px solid rgba(255,255,255,.4);padding-top:.8rem}
.angka b{display:block;font:700 1.7rem Georgia,serif}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#A9D59A,#FFE08F)}
[data-testid="stSidebar"] [data-testid="stSlider"],[data-testid="stSidebar"] [data-testid="stMultiSelect"],[data-testid="stSidebar"] [data-testid="stFileUploader"]{background:rgba(255,255,255,.6);border-radius:16px;padding:.8rem .9rem;box-shadow:0 4px 12px rgba(20,67,42,.15);transition:transform .2s}
[data-testid="stSidebar"] [data-testid="stSlider"]:hover,[data-testid="stSidebar"] [data-testid="stMultiSelect"]:hover,[data-testid="stSidebar"] [data-testid="stFileUploader"]:hover{transform:translateY(-4px)}
[data-testid="stSidebar"] label p{font-weight:600;color:#14432A}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section{border:2px dashed #1F6B43;border-radius:12px}
.judul-sisi{text-align:center;font:700 1.35rem Georgia,serif;color:#14432A}
.judul-sisi span{display:block;font-size:3rem;line-height:1.2;margin-bottom:1.1rem;animation:ayun 2.5s ease-in-out infinite}
[data-testid="stImage"] img{border-radius:8px;max-width:100%}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#1F6B43,#F0A62A);height:4px}
.kepala{background-size:250% 250%;animation:alir 8s ease infinite;position:relative;overflow:hidden}
.daun{position:absolute;right:2rem;top:1.2rem;font-size:3rem;animation:ayun 2.5s ease-in-out infinite}
.angka span{transition:transform .2s;cursor:default}
.angka span:hover{transform:scale(1.15)}
[data-testid="stImage"] img,[data-testid="stMetric"],[data-testid="stAlert"],[data-testid="stVegaLiteChart"],[data-testid="stDataFrame"]{transition:transform .25s,box-shadow .25s}
[data-testid="stImage"] img:hover{transform:scale(1.08) rotate(1deg);box-shadow:0 10px 22px rgba(20,67,42,.35)}
[data-testid="stMetric"]:hover,[data-testid="stAlert"]:hover,[data-testid="stVegaLiteChart"]:hover,[data-testid="stDataFrame"]:hover{transform:translateY(-5px)}
button{transition:transform .2s}
button:hover{transform:translateY(-3px) scale(1.04)}
[data-baseweb="tab-panel"]{animation:muncul .6s ease}
@keyframes alir{0%,100%{background-position:0% 50%}50%{background-position:100% 50%}}
@keyframes ayun{0%,100%{transform:rotate(-15deg) translateY(0)}50%{transform:rotate(20deg) translateY(10px)}}
@keyframes muncul{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){*{animation:none !important;transition:none !important}}
.hasil{background:rgba(255,255,255,.75);border-radius:18px;padding:1.2rem 1.5rem;box-shadow:0 8px 20px rgba(20,67,42,.15);display:flex;gap:1.5rem;align-items:center;flex-wrap:wrap;animation:muncul .6s ease}
.cincin{width:130px;height:130px;border-radius:50%;display:grid;place-items:center;animation:putar .9s ease}
.cincin div{width:100px;height:100px;border-radius:50%;background:#fff;display:grid;place-items:center;font:700 1.5rem Georgia,serif;color:#14432A}
.rinci{flex:1;min-width:220px}
.rinci h3{margin:0;padding:0}
.lencana{display:inline-block;border-radius:99px;padding:.15rem .8rem;color:#fff;font-size:.85rem}
.batang{height:10px;border-radius:9px;background:#E4E9D8;margin-bottom:.35rem}
.batang i{display:block;height:10px;border-radius:9px;background:linear-gradient(90deg,#1F6B43,#F0A62A);animation:isi 1.1s ease}
@keyframes isi{from{width:0}}
@keyframes putar{from{transform:rotate(-200deg) scale(.4);opacity:0}}
.foto{margin:0 0 .8rem;text-align:center}
.foto img{max-width:100%;border-radius:8px;transition:transform .25s}
.foto img:hover{transform:scale(1.08) rotate(1deg)}
.foto figcaption{font-size:.85rem;color:#5A6350}
</style>""", unsafe_allow_html=True)

# cari foto sampel di folder contoh (termasuk subfolder, huruf besar/kecil bebas)
SAMPEL = {k: p for p in sorted(Path(__file__).parent.joinpath("contoh").rglob("*"), reverse=True)
          if p.suffix.lower() in (".jpg", ".jpeg", ".png") for k in INFO if p.stem.lower().startswith(k.lower())}

def gambar(tempat, img, caption="", width=None):
    # foto ditanam sebagai base64 agar tidak gagal dimuat browser
    if not isinstance(img, Image.Image): img = ImageOps.exif_transpose(Image.open(img))
    buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=90)
    lebar = f"{width}px" if width else "100%"
    tempat.markdown(f'<figure class="foto"><img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}" style="width:{lebar}">'
                    f'<figcaption>{escape(caption)}</figcaption></figure>', unsafe_allow_html=True)

def bukan_daun(h):
    # penyaring sederhana: hampir tidak ada warna hijau. Mati pucuk dikecualikan karena daunnya cokelat.
    hue, sat, val = np.asarray(h["img"].convert("HSV"), float).transpose(2, 0, 1)
    hijau = ((hue >= 35) & (hue <= 115) & (sat >= 50) & (val >= 30)).mean()
    return hijau < 0.03 and max(h["prob"], key=h["prob"].get) != INFO["Die_Back"][0]

@st.cache_resource(max_entries=1)  # RAM terbatas: satu model saja
def load(name):
    ck = torch.load(f"models/deploy_{name}.pt", map_location="cpu")
    net = build(name, len(ck["classes"]))
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    return net.eval(), ck["classes"]

def analyse(file, name):
    # disimpan di session_state supaya slider tidak memicu model dihitung ulang
    cache = st.session_state.setdefault("cache", {})
    key = (name, hashlib.md5(file.getvalue()).hexdigest())
    if key not in cache:
        net, classes = load(name)
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        prob, cam = gradcam(net, name, EVAL_TF(img).unsqueeze(0))
        cache[key] = dict(img=img.resize((224, 224)), cam=np.asarray(cam),
                          prob={INFO[c][0]: float(p) for c, p in zip(classes, prob)},
                          saran={INFO[c][0]: INFO[c][1] for c in classes})
    return cache[key]

def batang(df, x, y, color=None):
    enc = dict(x=alt.X(x, title=None), y=alt.Y(y, sort="-x", title=None, axis=alt.Axis(labelLimit=220)), tooltip=list(df.columns))
    if color:
        enc.update(color=alt.Color(color, legend=alt.Legend(orient="top", title=None),
                                   scale=alt.Scale(range=["#2F5D3A", "#C98A1B"])), yOffset=color)
    if x.startswith("Peluang"): enc["x"] = alt.X(x, title="Peluang (%)", scale=alt.Scale(domain=[0, 100]))
    st.altair_chart(alt.Chart(df).mark_bar(color="#1F6B43").encode(**enc).properties(width="container"))

def tabel_md(path):
    # comparison.md berisi beberapa tabel; tiap tabel dibaca terpisah
    tabel, rows = [], []
    for l in path.read_text().splitlines() + [""]:
        if l.strip().startswith("|"):
            r = [c.strip(" *") for c in l.strip().strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in r): rows.append(r)
        elif rows:
            tabel.append(pd.DataFrame(rows[1:], columns=rows[0])); rows = []
    return tabel

st.markdown('<div class="kepala"><span class="ms daun">eco</span><h1>Diagnosis Daun Mangga</h1>Periksa daun, bongkar alasan model, lalu cari titik lemahnya.<div class="angka">'
            '<span><b>8</b>kondisi daun</span><span><b>99,2%</b>akurasi MobileNetV3</span><span><b>99,9%</b>akurasi ResNet50</span><span><b>779</b>foto uji</span></div></div>', unsafe_allow_html=True)

models = [n for n in NAMA if Path(f"models/deploy_{n}.pt").exists()]
if not models:
    st.error("Model belum ada di folder models/. Jalankan train.py dulu."); st.stop()

batas = 0.70  # di bawah ini ditandai "Belum yakin"

with st.sidebar:
    st.markdown('<div class="judul-sisi"><span class="ms">eco</span>Pengaturan</div>', unsafe_allow_html=True)
    dipakai = st.multiselect(":material/psychology: Model", models, default=models[:1], format_func=NAMA.get)
    ada = sorted(SAMPEL)
    contoh = st.multiselect(":material/imagesmode: Foto contoh", ada, default=[k for k in ("Anthracnose", "Healthy", "Sooty_Mould") if k in ada],
                            format_func=lambda k: INFO[k][0]) if ada else []
    if not ada:
        st.warning(f"Foto contoh belum ditemukan. Taruh file .jpg di: {Path(__file__).parent / 'contoh'}")
    # kamera baru dinyalakan kalau diminta, supaya browser tidak langsung minta izin
    jepret = st.camera_input("Arahkan ke satu helai daun") if st.toggle(":material/photo_camera: Pakai kamera") else None
    unggah = st.file_uploader(":material/upload: Unggah fotomu", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

def berkas(data, nama):
    f = io.BytesIO(data); f.name = nama
    return f

files = (([berkas(jepret.getvalue(), "kamera.jpg")] if jepret else []) + list(unggah) + [berkas(SAMPEL[k].read_bytes(), f"{k}.jpg") for k in contoh])[:10]
asal = {f"{k}.jpg": INFO[k][0] for k in contoh}

hasil = {}
for m in dipakai:
    hasil[m] = {}
    for i, f in enumerate(files):
        try:
            with st.spinner(f"{NAMA[m]}: memeriksa {f.name}"): hasil[m][i] = analyse(f, m)
        except Exception as e:
            st.error(f"{f.name} gagal diproses: {e}")
    load.clear(); gc.collect()
siap = [i for i in range(len(files)) if dipakai and all(i in hasil[m] for m in dipakai)]
nama_file = {i: f"{i + 1}. {files[i].name}" for i in siap}

rows = []
for i in siap:
    for m in dipakai:
        prob = hasil[m][i]["prob"]
        top = max(prob, key=prob.get)
        tolak = bukan_daun(hasil[m][i])
        rows.append({"Foto": nama_file[i], "Model": NAMA[m], "Prediksi": "Bukan daun" if tolak else top, "Keyakinan (%)": round(prob[top] * 100, 1),
                     "Status": "Ditolak" if tolak else "Yakin" if prob[top] >= batas else "Belum yakin"})
tabel = pd.DataFrame(rows)

t0, t1, t2, t3, t4 = st.tabs(["Beranda", "Hasil", "Cara model memutuskan", "Analisis error", "Perbandingan model"])
KOSONG = "Pilih model dan unggah foto daun lewat panel di kiri."

def kartu(judul, isi, ikon):
    return f'<div class="kartu"><span class="ms ikon">{ikon}</span><b>{judul}</b>{isi}</div>'

with t0:
    st.subheader("Cara pakai")
    for col, args in zip(st.columns(3), [("1. Pilih foto", "Pakai foto contoh, unggah, atau jepret dengan kamera di panel kiri.", "photo_camera"),
                                         ("2. Lihat hasil", "Buka tab Hasil untuk tabel dan grafik diagnosis.", "bar_chart"),
                                         ("3. Cek alasannya", "Tab Cara model memutuskan menunjukkan area daun yang diperhatikan.", "search")]):
        col.markdown(kartu(*args), unsafe_allow_html=True)
    st.subheader("Kondisi daun yang dikenali")
    for n, (kunci_kelas, (label, saran)) in enumerate(INFO.items()):
        if n % 4 == 0: kolom = st.columns(4)
        if kunci_kelas in SAMPEL: gambar(kolom[n % 4], SAMPEL[kunci_kelas])
        kolom[n % 4].markdown(kartu(label, saran, {"Anthracnose": "coronavirus", "Bacterial_Canker": "microbiology", "Cutting_Weevil": "content_cut", "Die_Back": "park", "Gall_Midge": "pest_control", "Healthy": "verified", "Powdery_Mildew": "grain", "Sooty_Mould": "blur_on"}.get(kunci_kelas, "eco")), unsafe_allow_html=True)

with t1:
    if tabel.empty: st.info(KOSONG)
    else:
        x, y, z = st.columns(3)
        x.metric(":material/eco: Foto diperiksa", len(siap))
        y.metric(":material/check_circle: Prediksi yakin", int((tabel["Status"] == "Yakin").sum()))
        z.metric(":material/warning: Prediksi ragu", int((tabel["Status"] != "Yakin").sum()))
        for i in siap:
            kiri, kanan = st.columns([1, 3])
            gambar(kiri, hasil[dipakai[0]][i]["img"], files[i].name)
            for m in dipakai:
                h = hasil[m][i]
                urut = sorted(h["prob"].items(), key=lambda kv: -kv[1])[:3]
                top, p = urut[0]
                yakin = p >= batas
                warna = "#1F6B43" if yakin else "#B3741A"
                peluang = "".join(f'<small>{k}: {v * 100:.1f}%</small><div class="batang"><i style="width:{v * 100:.1f}%"></i></div>' for k, v in urut)
                if bukan_daun(h):
                    kanan.warning(f"**Sepertinya ini bukan daun mangga** ({NAMA[m]}). Foto satu helai daun dari dekat dengan latar polos.")
                    continue
                saran = h["saran"][top] if yakin else "Foto ulang di tempat terang atau tanyakan ke penyuluh."
                kanan.markdown(f'<div class="hasil"><div class="cincin" style="background:conic-gradient({warna} {p * 360:.0f}deg,#E4E9D8 0)"><div>{p * 100:.0f}%</div></div>'
                               f'<div class="rinci"><span class="lencana" style="background:{warna}">{"Yakin" if yakin else "Belum yakin"}</span> <small>{NAMA[m]}</small>'
                               f'<h3>{top}</h3>{peluang}<p><span class="ms">lightbulb</span> {saran}</p></div></div>', unsafe_allow_html=True)
        st.subheader("Tabel hasil")
        st.dataframe(tabel, hide_index=True, column_config={"Keyakinan (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})
        st.download_button("Unduh tabel (CSV)", tabel.to_csv(index=False), "hasil_diagnosis.csv", "text/csv")
        if len(siap) > 1:
            st.subheader("Sebaran hasil")
            d = tabel.groupby(["Prediksi", "Model"]).size().reset_index(name="Jumlah")
            st.altair_chart(alt.Chart(d).mark_arc(innerRadius=60).encode(theta="sum(Jumlah):Q", tooltip=list(d.columns),
                            color=alt.Color("Prediksi:N", scale=alt.Scale(scheme="goldgreen"))).properties(height=280))

with t2:
    if tabel.empty: st.info(KOSONG)
    else:
        i = st.selectbox("Foto yang dibedah", siap, format_func=nama_file.get)
        a, b = st.columns(2)
        pekat = a.slider("Kepekatan peta panas", 0.2, 0.9, 0.5, 0.05)
        fokus = b.slider("Tampilkan hanya area terpenting", 0.0, 0.9, 0.0, 0.05, help="Semakin tinggi, semakin sedikit area yang tersisa.")
        for m in dipakai:
            h = hasil[m][i]
            top = max(h["prob"], key=h["prob"].get)
            st.subheader(f"{NAMA[m]}: {top if h['prob'][top] >= batas else 'belum yakin'}")
            if bukan_daun(h): st.warning("Foto ini sepertinya bukan daun mangga, jadi tebakan di bawah tidak bisa dipakai.")
            panas = Image.fromarray((matplotlib.colormaps["inferno"](h["cam"])[..., :3] * 255).astype(np.uint8))
            topeng = Image.fromarray(((h["cam"] >= fokus) * 255).astype(np.uint8))
            asli = np.asarray(h["img"])
            sorot = np.where(h["cam"][..., None] >= fokus, asli, (asli * 0.15).astype(np.uint8))
            c1, c2, c3 = st.columns(3)
            gambar(c1, h["img"], "1. Foto masukan", 300)
            gambar(c2, Image.composite(Image.blend(h["img"], panas, pekat), h["img"], topeng), "2. Peta panas (Grad-CAM)", 300)
            gambar(c3, Image.fromarray(sorot), "3. Area yang diperhatikan", 300)
            df = pd.DataFrame({"Kelas": list(h["prob"]), "Peluang (%)": [round(v * 100, 1) for v in h["prob"].values()]})
            st.caption("Kuning terang pada peta panas berarti paling berpengaruh ke jawaban. Grafik di bawah: peluang tiap kondisi.")
            batang(df, "Peluang (%):Q", "Kelas:N")
            if h["prob"][top] >= batas: st.write(f"**Saran:** {h['saran'][top]}")
            else: st.warning("Keyakinan rendah. Foto ulang di tempat terang atau tanyakan ke penyuluh.")

with t3:
    st.subheader("Uji dengan foto yang kamu tahu jawabannya")
    if tabel.empty: st.info(KOSONG)
    else:
        kelas = sorted({k for m in dipakai for i in siap for k in hasil[m][i]["prob"]})
        kunci = st.data_editor(pd.DataFrame({"Foto": [nama_file[i] for i in siap], "Label asli": pd.Series([asal.get(files[i].name) for i in siap], dtype="object")}),
                               hide_index=True, disabled=["Foto"], key="kunci_" + "_".join(nama_file[i] for i in siap),
                               column_config={"Label asli": st.column_config.SelectboxColumn(options=kelas)})
        cek = tabel.merge(kunci.dropna(), on="Foto")
        if cek.empty: st.caption("Isi kolom Label asli untuk menghitung akurasi dan kesalahan.")
        else:
            cek["Benar"] = cek["Prediksi"] == cek["Label asli"]
            for col, m in zip(st.columns(len(dipakai)), dipakai):
                d = cek[cek["Model"] == NAMA[m]]
                col.metric(f"Akurasi {NAMA[m]}", f"{d['Benar'].mean() * 100:.0f}%", f"{int((~d['Benar']).sum())} salah dari {len(d)}", delta_color="off")
                col.write("Matriks kebingungan (baris: asli, kolom: prediksi)")
                col.dataframe(pd.crosstab(d["Label asli"], d["Prediksi"]))
            salah = cek[~cek["Benar"]]
            if salah.empty: st.success("Tidak ada kesalahan pada foto yang diberi label.")
            else:
                st.write("**Daftar kesalahan** (bedah fotonya di tab Cara model memutuskan)")
                st.dataframe(salah[["Foto", "Model", "Label asli", "Prediksi", "Keyakinan (%)"]], hide_index=True)
    st.subheader("Uji ketahanan: kapan model mulai salah?")
    if (R / "ketahanan.csv").exists():
        k = pd.read_csv(R / "ketahanan.csv")
        batang(k, "Akurasi:Q", "Kondisi:N", "Model:N")
        st.dataframe(k.pivot(index="Kondisi", columns="Model", values="Akurasi"))
        st.write("Diuji pada 160 foto uji (20 per kelas). **Foto buram adalah kelemahan terbesar**: akurasi kedua model turun ke bawah 60%. ResNet50 juga lebih lemah pada foto gelap.")
    if not tabel.empty:
        st.write("**Coba sendiri:** rusak satu foto dan lihat apakah jawabannya berubah.")
        j = st.selectbox("Foto", siap, format_func=nama_file.get, key="rusak")
        x, y, z = st.columns(3)
        terang = x.slider("Kecerahan", 0.2, 2.0, 1.0, 0.1)
        buram = y.slider("Buram", 0.0, 6.0, 0.0, 0.5)
        putar = z.slider("Putar (derajat)", -90, 90, 0, 5)
        img = ImageOps.exif_transpose(Image.open(files[j])).convert("RGB").resize((448, 448))
        img = ImageEnhance.Brightness(img).enhance(terang).filter(ImageFilter.GaussianBlur(buram)).rotate(putar, fillcolor=(255, 255, 255))
        buf = io.BytesIO(); img.save(buf, "PNG")
        kiri, kanan = st.columns([1, 2])
        gambar(kiri, img)
        for m in dipakai:
            p = analyse(berkas(buf.getvalue(), "uji.png"), m)["prob"]; load.clear()
            baru, lama = max(p, key=p.get), max(hasil[m][j]["prob"], key=hasil[m][j]["prob"].get)
            kanan.metric(NAMA[m], baru, f"{p[baru] * 100:.1f}% yakin, " + ("tetap" if baru == lama else f"berubah dari {lama}"), delta_color="off")
    st.subheader("Kesalahan pada data uji: kedua model")
    if (R / "salah.csv").exists():
        e = pd.read_csv(R / "salah.csv")
        mb, rn = (e["Model"] == "MobileNetV3").sum(), (e["Model"] == "ResNet50").sum()
        x, y = st.columns(2)
        x.metric("MobileNetV3", f"{mb} salah", "dari 779 foto", delta_color="off")
        y.metric("ResNet50", f"{rn} salah", "dari 779 foto", delta_color="off")
        batang(e.groupby(["Asli", "Model"]).size().reset_index(name="Jumlah"), "Jumlah:Q", "Asli:N", "Model:N")
        st.write("MobileNetV3 paling sering keliru pada **embun jelaga yang dikira lalat puru** (4 foto). Satu daun sehat dikira mati pucuk dengan keyakinan 96%, "
                 "jadi batas keyakinan tidak menangkap semua kesalahan. ResNet50 hanya salah pada satu foto yang daunnya nyaris tidak terlihat.")
        model_e = st.radio("Lihat foto yang salah", ["MobileNetV3", "ResNet50"], horizontal=True)
        d = e[e["Model"] == model_e]
        st.dataframe(d.drop(columns=["Foto", "Model"]), hide_index=True)
        kolom = st.columns(3)
        for n, r in enumerate(d.itertuples()):
            if (R / "salah" / r.Foto).exists():
                gambar(kolom[n % 3], R / "salah" / r.Foto, f"Asli {INFO[r.Asli][0]}, ditebak {INFO[r.Prediksi][0]} ({r.Keyakinan}%)")
    pilih = st.radio("Gambar", ["cm_mobilenet_v3.png", "cm_resnet50.png"], horizontal=True,
                     format_func={"cm_mobilenet_v3.png": "Confusion matrix MobileNetV3", "cm_resnet50.png": "Confusion matrix ResNet50", "error_examples.png": "Contoh salah prediksi"}.get)
    if (R / pilih).exists(): st.image(str(R / pilih))
    else: st.caption("File belum ada di folder results/.")

with t4:
    semua = tabel_md(R / "comparison.md") if (R / "comparison.md").exists() else []
    if not semua: st.info("Belum ada hasil. Jalankan train.py dulu.")
    nama_kolom = {"index": "Model", "accuracy": "Accuracy", "macro_f1": "Macro F1", "size_mb": "Ukuran (MB)", "train_minutes": "Waktu latih (menit)",
                  "mobilenet_v3": "MobileNetV3", "resnet50": "ResNet50", "ensemble": "Ensemble"}
    for n, df in enumerate(semua):
        st.subheader("Perbandingan keseluruhan" if n == 0 else "F1 tiap kelas")
        st.dataframe(df.rename(columns={**nama_kolom, "index": "Model" if n == 0 else "Kelas"}), hide_index=True)
    for f, cap in [("comparison.png", "Accuracy dan macro F1"), ("f1_per_class.png", "F1 per kelas")]:
        if (R / f).exists(): st.image(str(R / f), caption=cap, width=700)

st.caption("Alat bantu, bukan pengganti ahli tanaman. Model hanya mengenal 8 kelas daun mangga.")