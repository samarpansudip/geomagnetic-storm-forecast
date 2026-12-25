"""Build the model inputs. Every input uses only data from before the forecast."""

import pandas as pd

HORIZONS = [3, 6, 12, 24]
HOURS_27_DAYS = 27 * 24  # one rotation of the Sun, seen from Earth


def build_features(df):
    """Return one row of inputs for each hour, made only from earlier hours."""
    # The row 03:00 is the average from 03:00 to 04:00, so at 03:00 we do not
    # know it yet. shift(1) moves everything down by one hour.
    past = df.shift(1)

    # Energy input: speed x southward Bz. Northward Bz counts as zero.
    south = (-past["Bz"]).clip(lower=0)
    past["vbs"] = past["speed"] * south / 1000  # mV/m

    out = pd.DataFrame(index=df.index)

    # The newest solar wind values
    for name in ["B", "By", "Bz", "speed", "density", "pressure", "vbs"]:
        out[f"{name}_last"] = past[name]

    # The recent history, over the last 3, 6 and 24 hours
    for hours in [3, 6, 24]:
        window = past.rolling(hours, min_periods=1)
        out[f"Bz_min_{hours}h"] = window["Bz"].min()
        out[f"vbs_mean_{hours}h"] = window["vbs"].mean()
        out[f"speed_mean_{hours}h"] = window["speed"].mean()
        out[f"density_mean_{hours}h"] = window["density"].mean()

    # Is the wind getting faster?
    out["speed_change_6h"] = past["speed"] - past["speed"].shift(6)

    # Kp history: the last finished block, the one before, and the last day
    out["kp_last"] = past["kp"]
    out["kp_before"] = past["kp"].shift(3)
    out["kp_max_24h"] = past["kp"].rolling(24, min_periods=1).max()

    # Kp one solar rotation before each target time
    for h in HORIZONS:
        out[f"kp_27d_before_{h}h"] = df["kp"].shift(HOURS_27_DAYS - h)

    # Slow changes: solar activity of the day before, season and time of day
    out["f107_yesterday"] = df["f107"].shift(24)
    out["month"] = df.index.month
    out["hour"] = df.index.hour
    return out


def main():
    df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)
    table = pd.read_csv("data/processed/forecast_table.csv", index_col="time", parse_dates=True)

    features = build_features(df).loc[table.index]
    features.to_csv("data/processed/features.csv")

    train = features[table["split"] == "train"]
    print("Rows and inputs:", features.shape)
    print("\nMissing in training (%), only inputs with gaps:")
    missing = train.isna().mean() * 100
    print(missing[missing > 0].round(2).to_string())

    print("\nCheck by eye, 29 October 2003:")
    columns = ["Bz_last", "Bz_min_3h", "speed_last", "vbs_mean_3h", "kp_last"]
    print(train.loc["2003-10-29", columns].round(1).to_string())


if __name__ == "__main__":
    main()
