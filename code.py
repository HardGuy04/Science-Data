import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from wordcloud import WordCloud
import networkx as nx
import os
import pycountry
import pycountry_convert as pc

os.makedirs("charts", exist_ok=True)
sns.set_style("whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'axes.titleweight': 'bold',
    'figure.figsize': (12, 6),
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

SOURCE_NOTE = "Nguồn: World Bank (2000–2021) | Xử lý: Python + Pandas/Seaborn/Plotly"

def fetch_indicator(indicator):
    url = f"http://api.worldbank.org/v2/country/all/indicator/{indicator}?format=json&per_page=20000&date=2000:2021"
    try:
        data = requests.get(url, timeout=30).json()
    except:
        return pd.DataFrame()
    rows = []
    for entry in data[1]:
        iso = entry["countryiso3code"]
        if iso:
            val = entry["value"] if entry["value"] is not None else 0
            rows.append([entry["country"]["value"], iso, int(entry["date"]), val])
    return pd.DataFrame(rows, columns=["country", "iso", "year", "value"])

print("Đang tải dữ liệu từ World Bank...")
gdp = fetch_indicator("NY.GDP.MKTP.CD")
gdp_pc = fetch_indicator("NY.GDP.PCAP.CD")
gdp_growth = fetch_indicator("NY.GDP.MKTP.KD.ZG")

df = gdp.merge(gdp_pc, on=["country", "iso", "year"], suffixes=("_gdp", "_gdp_pc"))
df = df.merge(gdp_growth, on=["country", "iso", "year"])
df.columns = ["country", "iso", "year", "gdp", "gdp_percap", "gdp_growth"]
df = df.fillna(0)

df["gdp_percap_yoy"] = df.groupby("iso")["gdp_percap"].pct_change().fillna(0) * 100

valid_iso = {c.alpha_3 for c in pycountry.countries}
df = df[df["iso"].isin(valid_iso)]

def get_continent(iso):
    try:
        a2 = pc.country_alpha3_to_country_alpha2(iso)
        code = pc.country_alpha2_to_continent_code(a2)
        return {"AF": "Africa", "AS": "Asia", "EU": "Europe",
                "NA": "North America", "SA": "South America", "OC": "Oceania"}.get(code, "Unknown")
    except:
        return "Unknown"

df["continent"] = df["iso"].apply(get_continent)
df = df[df["continent"] != "Unknown"]
df.to_csv("world_gdp_clean_full.csv", index=False)

latest_year = df["year"].max()
df_latest = df[df["year"] == latest_year].copy()

plt.figure(figsize=(12, 6))
sns.histplot(df_latest["gdp_growth"], kde=True, color="#1f77b4", bins=50, alpha=0.8)
plt.axvline(df_latest["gdp_growth"].mean(), color='red', linestyle='--', linewidth=2)
plt.title(f"Phân bố Tăng trưởng GDP Toàn cầu ({latest_year})")
plt.xlabel("Tăng trưởng GDP (%)")
plt.ylabel("Số lượng quốc gia")
plt.figtext(0.99, 0.01, SOURCE_NOTE, ha="right", fontsize=9, color="gray")
plt.savefig("charts/hist_gdp_growth.png")
plt.close()

plt.figure(figsize=(12, 6))
sns.histplot(df_latest["gdp_percap"], kde=True, color="#2ca02c", bins=50, alpha=0.8)
plt.xscale('log')
plt.title(f"Phân bố GDP Bình quân Đầu người ({latest_year}) – Thang log")
plt.xlabel("GDP bình quân đầu người (USD, log scale)")
plt.ylabel("Số lượng quốc gia")
plt.figtext(0.99, 0.01, SOURCE_NOTE, ha="right", fontsize=9, color="gray")
plt.savefig("charts/hist_gdp_percap.png")
plt.close()

plt.figure(figsize=(14, 7))
ax = sns.boxplot(data=df_latest, x="continent", y="gdp_growth", hue="continent", palette="Set2", linewidth=1.5, legend=False)
for i, mean in enumerate(df_latest.groupby("continent")["gdp_growth"].mean()):
    ax.text(i, mean + 0.5, f"{mean:.2f}%", ha='center', va='bottom', fontweight='bold', color='red')
plt.title(f"Tăng trưởng GDP theo Châu lục ({latest_year})")
plt.xlabel("Châu lục")
plt.ylabel("Tăng trưởng GDP (%)")
plt.figtext(0.99, 0.01, SOURCE_NOTE, ha="right", fontsize=9, color="gray")
plt.savefig("charts/box_gdp_growth_by_continent.png")
plt.close()

plt.figure(figsize=(12, 6))
ax = sns.violinplot(x=df_latest["gdp_growth"], color="#DAA520", inner="quartile", linewidth=2, cut=0)
q1, med, q3 = np.percentile(df_latest["gdp_growth"], [25, 50, 75])
for val, label in zip([q1, med, q3], ["Q1", "Median", "Q3"]):
    ax.text(val, 0.12, f"{label}: {val:.1f}%", ha='center', va='bottom', fontweight='bold', color='black', fontsize=9,
            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
plt.title(f"Phân bố Tăng trưởng GDP Toàn cầu ({latest_year})\nViolin Plot với IQR")
plt.xlabel("gdp_growth (%)")
plt.ylabel("Mật độ phân bố")
plt.xlim(-25, 40)
plt.figtext(0.99, 0.01, SOURCE_NOTE, ha="right", fontsize=9, color="gray")
plt.savefig("charts/violin_gdp_growth_exact.png")
plt.close()

median_time = df.groupby("year")["gdp_percap"].median().reset_index()
fig = px.area(median_time, x="year", y="gdp_percap", title="Xu hướng GDP Bình quân Đầu người Trung vị (2000–2021)",
              labels={"gdp_percap": "GDP bình quân (USD)", "year": "Năm"})
fig.add_annotation(text=SOURCE_NOTE, xref="paper", yref="paper", x=0.98, y=0.02, showarrow=False, font=dict(size=9, color="gray"))
fig.write_html("charts/area_gdp_percap.html")

fig = px.scatter(df_latest, x="gdp_percap", y="gdp_growth", color="continent", hover_name="country", log_x=True,
                 title="Mối quan hệ: GDP Bình quân vs Tăng trưởng GDP",
                 labels={"gdp_percap": "GDP bình quân (USD, log)", "gdp_growth": "Tăng trưởng (%)"})
fig.add_annotation(text=SOURCE_NOTE, xref="paper", yref="paper", x=0.98, y=0.02, showarrow=False, font=dict(size=9, color="gray"))
fig.write_html("charts/scatter_gdp.html")

corr = df_latest[["gdp", "gdp_percap", "gdp_growth"]].corr()
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".3f", square=True, linewidths=.5)
plt.title("Ma trận Tương quan giữa GDP, GDP/cap và Tăng trưởng")
plt.figtext(0.99, 0.01, SOURCE_NOTE, ha="right", fontsize=9, color="gray")
plt.savefig("charts/heatmap_corr.png")
plt.close()

df_latest.loc[:, "gdp_trillion"] = df_latest["gdp"] / 1e12
fig = px.treemap(df_latest, path=["continent", "country"], values="gdp_trillion", color="continent",
                 title=f"Tổng GDP theo Châu lục & Quốc gia ({latest_year}) – Đơn vị: Nghìn tỷ USD")
fig.add_annotation(text=SOURCE_NOTE, xref="paper", yref="paper", x=0.98, y=0.02, showarrow=False, font=dict(size=9, color="gray"))
fig.write_html("charts/treemap_gdp.html")

fig = px.sunburst(df_latest, path=["continent", "country"], values="gdp_trillion", color="continent",
                  title=f"Tổng GDP theo Châu lục & Quốc gia ({latest_year}) – Đơn vị: Nghìn tỷ USD")
fig.add_annotation(text=SOURCE_NOTE, xref="paper", yref="paper", x=0.98, y=0.02, showarrow=False, font=dict(size=9, color="gray"))
fig.write_html("charts/sunburst_gdp.html")

df_latest.loc[:, "gdp_billion"] = df_latest["gdp"] / 1e9
fig = px.choropleth(df_latest, locations="iso", color="gdp_billion", hover_name="country",
                    color_continuous_scale="YlOrRd", projection="natural earth",
                    title=f"Tổng GDP Quốc gia ({latest_year}) – Đơn vị: Tỷ USD")
fig.add_annotation(text=SOURCE_NOTE, xref="paper", yref="paper", x=0.98, y=0.02, showarrow=False, font=dict(size=9, color="gray"))
fig.write_html("charts/map_gdp.html")

fig = px.choropleth(df_latest, locations="iso", color="gdp_percap", hover_name="country",
                    color_continuous_scale="Viridis", projection="natural earth",
                    title=f"GDP Bình quân Đầu người ({latest_year}) – Đơn vị: USD")
fig.add_annotation(text=SOURCE_NOTE, xref="paper", yref="paper", x=0.98, y=0.02, showarrow=False, font=dict(size=9, color="gray"))
fig.write_html("charts/map_gdp_percap.html")

wc_data = {row["country"]: row["gdp"] for _, row in df_latest.iterrows()}
wc = WordCloud(width=1600, height=900, background_color="white", colormap="inferno").generate_from_frequencies(wc_data)
plt.figure(figsize=(16, 9))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud: Quy mô GDP các Quốc gia", pad=20)
plt.figtext(0.99, 0.01, SOURCE_NOTE, ha="right", fontsize=9, color="gray")
plt.savefig("charts/wordcloud_gdp.png")
plt.close()

G = nx.from_pandas_adjacency(corr.round(2))
plt.figure(figsize=(7, 7))
pos = nx.spring_layout(G, k=3, iterations=50)
nx.draw(G, pos, with_labels=True, node_color="#87CEEB", node_size=2500, edge_color="gray", linewidths=2, font_size=11, font_weight='bold')
plt.title("Mạng Tương quan giữa các Chỉ số GDP")
plt.figtext(0.99, 0.01, SOURCE_NOTE, ha="right", fontsize=9, color="gray")
plt.savefig("charts/network_corr.png")
plt.close()

plt.figure(figsize=(12, 6))
sns.histplot(df_latest["gdp"], kde=True, color="#e74c3c", bins=50, alpha=0.8)
plt.xscale('log')
plt.title(f"Phân bố Tổng GDP Quốc gia ({latest_year}) – Thang log")
plt.xlabel("Tổng GDP (USD, log scale)")
plt.ylabel("Số lượng quốc gia")
plt.figtext(0.99, 0.01, SOURCE_NOTE, ha="right", fontsize=9, color="gray")
plt.savefig("charts/hist_gdp_total.png")
plt.close()

print("\n" + "="*70)
print("HOÀN TẤT! Tất cả biểu đồ đã được lưu")
print(f"Năm dữ liệu: {latest_year}")
print("Các file quan trọng:")
print("   • world_gdp_clean_full.csv")
print("   • charts/*.png / *.html")
print("="*70)