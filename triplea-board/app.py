import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
import re
import unicodedata

st.set_page_config(page_title="Triple-A Call-up & Trade Board", layout="wide")

# ---------- Data loading ----------
from pathlib import Path

@st.cache_data(show_spinner="Loading player data...")
def load_data():
    BASE_DIR = Path(__file__).parent
    data_dir = BASE_DIR / "data"

    batters = pd.read_csv(data_dir / "batters_board.csv")
    pitchers = pd.read_csv(data_dir / "pitchers_board.csv")
    return batters, pitchers

def ensure_cols(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    d = df.copy()
    d.columns = [c.strip() for c in d.columns]

    for c in ["Name", "Level", "Risk"]:
        if c not in d.columns:
            raise ValueError(f"Missing required column: {c}")

    if "Org" not in d.columns: d["Org"] = "Unknown"
    if "Age" not in d.columns: d["Age"] = np.nan
    if "Pos" not in d.columns: d["Pos"] = "Unknown"
    if "Profile" not in d.columns: d["Profile"] = "Unknown"

    if "FinalCallUpScore" not in d.columns:
        d["FinalCallUpScore"] = d["PromotionScore"] if "PromotionScore" in d.columns else d["Level"]

    # numeric coercion (prevents filters from killing everything)
    for c in ["Level", "Risk", "Age", "FinalCallUpScore"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # handedness
    if kind == "batters":
        if "Bats" not in d.columns: d["Bats"] = np.nan
    else:
        if "Throws" not in d.columns: d["Throws"] = np.nan

    return d

# ---------- MiLB/MLB official page link helpers ----------
def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = s.encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s

@st.cache_data(show_spinner=False)
def lookup_mlbam_id_by_name(name: str):
    """
    Uses MLB StatsAPI people search. Returns MLBAM id or None.
    """
    try:
        url = "https://statsapi.mlb.com/api/v1/people/search"
        r = requests.get(url, params={"names": name, "active": "true"}, timeout=10)
        r.raise_for_status()
        data = r.json()
        people = data.get("people", [])
        if not people:
            return None

        key = re.sub(r"\s+", " ", name).strip().lower()
        for p in people:
            fn = re.sub(r"\s+", " ", str(p.get("fullName", ""))).strip().lower()
            if fn == key:
                return p.get("id")

        return people[0].get("id")
    except Exception:
        return None

@st.cache_data(show_spinner=False)
def add_player_links(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "mlbam_id" not in out.columns:
        out["mlbam_id"] = out["Name"].astype(str).apply(lookup_mlbam_id_by_name)

    def make_milb_url(row):
        if pd.isna(row["mlbam_id"]):
            return None
        return f"https://www.milb.com/player/{slugify(row['Name'])}-{int(row['mlbam_id'])}"

    def make_mlb_url(row):
        if pd.isna(row["mlbam_id"]):
            return None
        return f"https://www.mlb.com/player/{slugify(row['Name'])}-{int(row['mlbam_id'])}"

    out["milb_url"] = out.apply(make_milb_url, axis=1)
    out["mlb_url"] = out.apply(make_mlb_url, axis=1)
    return out

# ---------- Sidebar filters ----------
def sidebar_filters(d: pd.DataFrame, kind: str) -> pd.DataFrame:
    st.sidebar.header("Filters")
    prefix = f"{kind}_"

    # Reset filters for this tab
    if st.sidebar.button("Reset Filters", key=prefix + "reset"):
        for k in list(st.session_state.keys()):
            if k.startswith(prefix):
                del st.session_state[k]
        st.rerun()

    # Org
    orgs = ["All"] + sorted(d["Org"].dropna().astype(str).unique().tolist())
    org = st.sidebar.selectbox("Org", orgs, key=prefix + "org")

    # Age
    age_vals = d["Age"].dropna()
    if len(age_vals) > 0:
        age_min, age_max = int(age_vals.min()), int(age_vals.max())
    else:
        age_min, age_max = 18, 40
    age_range = st.sidebar.slider(
        "Age range",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
        key=prefix + "age_range"
    )

    # Pos
    pos_list = ["All"] + sorted(d["Pos"].dropna().astype(str).unique().tolist())
    pos = st.sidebar.selectbox("Pos", pos_list, key=prefix + "pos")

    # Handedness
    if kind == "batters":
        bats_list = ["All"] + sorted(d["Bats"].dropna().astype(str).unique().tolist())
        bats = st.sidebar.selectbox("Bats", bats_list, key=prefix + "bats")
    else:
        thr_list = ["All"] + sorted(d["Throws"].dropna().astype(str).unique().tolist())
        throws = st.sidebar.selectbox("Throws", thr_list, key=prefix + "throws")

    # Level / Risk
    lvl_vals = d["Level"].dropna()
    rsk_vals = d["Risk"].dropna()
    lvl_min, lvl_max = (float(lvl_vals.min()), float(lvl_vals.max())) if len(lvl_vals) else (0.0, 100.0)
    rsk_min, rsk_max = (float(rsk_vals.min()), float(rsk_vals.max())) if len(rsk_vals) else (0.0, 100.0)

    lvl = st.sidebar.slider("Level (min)", lvl_min, lvl_max, lvl_min, key=prefix + "lvl_min")
    rsk = st.sidebar.slider("Risk (max)", rsk_min, rsk_max, rsk_max, key=prefix + "rsk_max")

    out = d.copy()
    if org != "All":
        out = out[out["Org"].astype(str) == org]

    out = out[(out["Age"].isna()) | ((out["Age"] >= age_range[0]) & (out["Age"] <= age_range[1]))]

    if pos != "All":
        out = out[out["Pos"].astype(str) == pos]

    if kind == "batters":
        if bats != "All":
            out = out[out["Bats"].astype(str) == bats]
    else:
        if throws != "All":
            out = out[out["Throws"].astype(str) == throws]

    out = out[(out["Level"] >= lvl) & (out["Risk"] <= rsk)]
    return out

# ---------- UI blocks ----------
def quadrant_overview(d: pd.DataFrame, title: str):
    # Pure overview chart (no click handling)
    if len(d) == 0:
        st.warning("No rows after filters.")
        return

    d2 = d.dropna(subset=["Risk", "Level"]).reset_index(drop=True)
    if len(d2) == 0:
        st.warning("All rows have NaN in Risk/Level.")
        return

    fig = px.scatter(
        d2,
        x="Risk",
        y="Level",
        hover_name="Name",
    )
    x_med = float(d2["Risk"].median())
    y_med = float(d2["Level"].median())
    fig.add_vline(x=x_med, line_dash="dash")
    fig.add_hline(y=y_med, line_dash="dash")
    fig.update_layout(height=650, title=title)

    st.plotly_chart(fig, use_container_width=True)

def player_card(row: pd.Series, kind: str):
    st.subheader(f"🧾 {row.get('Name', '(unknown)')}")

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Level",
        f"{row.get('Level', np.nan):.2f}"
        if pd.notna(row.get("Level")) else "NA"
    )
    c2.metric(
        "Risk",
        f"{row.get('Risk', np.nan):.2f}"
        if pd.notna(row.get("Risk")) else "NA"
    )
    c3.metric(
        "FinalCallUpScore",
        f"{row.get('FinalCallUpScore', np.nan):.2f}"
        if pd.notna(row.get("FinalCallUpScore")) else "NA"
    )

    meta = {
        "Org": row.get("Org"),
        "Age": row.get("Age"),
        "Pos": row.get("Pos"),
        "Profile": row.get("Profile"),
        "Bats": row.get("Bats") if kind == "batters" else None,
        "Throws": row.get("Throws") if kind == "pitchers" else None,
    }
    st.write(meta)

    # ===== Official page buttons (auto search, always clickable) =====
    player_name = row.get("Name", "")
    q = player_name.replace(" ", "+")

    milb_url = f"https://www.google.com/search?q=site:milb.com+{q}"
    mlb_url = f"https://www.mlb.com/search?q={q}"

    b1, b2 = st.columns(2)
    b1.link_button("🔗 Search on MiLB (Google)", milb_url)
    b2.link_button("🔗 Search on MLB", mlb_url)


    # ===== Debug / full row (optional, but keep) =====
    st.caption("Full row")
    st.dataframe(
        pd.DataFrame(row).rename(columns={0: "value"}),
        use_container_width=True
    )


def pick_player_table(d: pd.DataFrame, kind: str):
    """
    Stable interaction: select a row from a table -> show player card.
    """
    if len(d) == 0:
        st.info("No rows to display.")
        return None

    # columns to show
    cols = ["Name", "Org", "Age", "Pos", "Level", "Risk", "FinalCallUpScore"]
    if kind == "batters":
        cols.insert(4, "Bats")
    else:
        cols.insert(4, "Throws")

    cols = [c for c in cols if c in d.columns]

    show = d[cols].sort_values("FinalCallUpScore", ascending=False).reset_index(drop=True)

    event = st.dataframe(
        show,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"{kind}_table"
    )

    sel = []
    try:
        sel = event.selection.rows
    except Exception:
        sel = []

    if sel:
        return d.sort_values("FinalCallUpScore", ascending=False).reset_index(drop=True).iloc[sel[0]]

    return None

def main():
    batters_raw, pitchers_raw = load_data()

    # sanity check
    st.write("Batters raw rows:", len(batters_raw), "Pitchers raw rows:", len(pitchers_raw))

    tab1, tab2 = st.tabs(["Batters", "Pitchers"])

    # ---------- Batters ----------
    with tab1:
        st.title("Triple-A Call-up & Trade Board — Batters")

        d = ensure_cols(batters_raw, "batters")
        d_f = sidebar_filters(d, "batters").reset_index(drop=True)
        st.write("Rows after filter:", len(d_f))

        # add official links (cached)
        d_f = add_player_links(d_f)

        left, right = st.columns([2, 1])

        with left:
            st.subheader("Quadrant Overview (Level × Risk)")
            quadrant_overview(d_f, "Batters: Level vs Risk")

            st.subheader("Pick a player (table)")
            picked = pick_player_table(d_f, "batters")

        with right:
            if picked is None:
                st.info("從左邊表格選一個球員，這裡會出現球員卡與官網連結。")
            else:
                player_card(picked, "batters")

    # ---------- Pitchers ----------
    with tab2:
        st.title("Triple-A Call-up & Trade Board — Pitchers")

        d = ensure_cols(pitchers_raw, "pitchers")
        d_f = sidebar_filters(d, "pitchers").reset_index(drop=True)
        st.write("Rows after filter:", len(d_f))

        d_f = add_player_links(d_f)

        left, right = st.columns([2, 1])

        with left:
            st.subheader("Quadrant Overview (Level × Risk)")
            quadrant_overview(d_f, "Pitchers: Level vs Risk")

            st.subheader("Pick a player (table)")
            picked = pick_player_table(d_f, "pitchers")

        with right:
            if picked is None:
                st.info("從左邊表格選一個球員，這裡會出現球員卡與官網連結。")
            else:
                player_card(picked, "pitchers")

if __name__ == "__main__":
    main()





