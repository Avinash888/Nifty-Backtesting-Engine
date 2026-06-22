import yfinance as yf
import pandas as pd
import numpy as np
from flatlib import const
from flatlib.chart import Chart
from flatlib.geopos import GeoPos
from flatlib.datetime import Datetime
from vedicastro.utils import dms_to_decdeg
from timezonefinder import TimezoneFinder
from datetime import datetime

# --- Pivot Point Calculator ---
def add_pivots(df):
    df["Pivot"] = (df["High"] + df["Low"] + df["Close"]) / 3
    df["R1"] = 2*df["Pivot"] - df["Low"]
    df["S1"] = 2*df["Pivot"] - df["High"]
    df["R2"] = df["Pivot"] + (df["High"] - df["Low"])
    df["S2"] = df["Pivot"] - (df["High"] - df["Low"])
    return df

# --- Vedic Horoscope Data ---
class VedicHoroscopeData:
    def __init__(self, year, month, day, hour, minute, second, latitude, longitude,
                 ayanamsa="Krishnamurti", house_system="Placidus"):
        self.year, self.month, self.day = year, month, day
        self.hour, self.minute, self.second = hour, minute, second
        self.latitude, self.longitude = latitude, longitude
        self.ayanamsa = ayanamsa
        self.house_system = house_system
        self.time_zone = TimezoneFinder().timezone_at(lat=self.latitude, lng=self.longitude)
        self.chart_time = datetime(self.year, self.month, self.day, self.hour, self.minute)
        self.utc = 5.5  # IST offset

    def generate_chart(self):
        date = Datetime([self.year, self.month, self.day],
                        ["+", self.hour, self.minute, self.second], self.utc)
        geopos = GeoPos(self.latitude, self.longitude)
        chart = Chart(date, geopos, IDs=const.LIST_OBJECTS,
                      hsys=const.HOUSES_PLACIDUS, mode=const.AY_KRISHNAMURTI)
        return chart

    def get_moon_nakshatra(self, chart):
        moon = chart.get(const.MOON)
        deg = moon.lon % 360
        nakshatra_index = int(deg // 13.332)
        NAKSHATRAS = ['Ashwini','Bharani','Krittika','Rohini','Mrigashīrsha','Ardra','Punarvasu','Pushya',
                      'Āshleshā','Maghā','PūrvaPhalgunī','UttaraPhalgunī','Hasta','Chitra','Svati','Vishakha',
                      'Anuradha','Jyeshtha','Mula','PurvaAshadha','UttaraAshadha','Shravana','Dhanishta',
                      'Shatabhisha','PurvaBhādrapadā','UttaraBhādrapadā','Revati']
        return NAKSHATRAS[nakshatra_index]

# --- Check hourly candles for target/stoploss ---
def check_target_stoploss(ticker, entry_time, target_price, stoploss_price):
    data_hourly = yf.download(ticker, start=entry_time, period="5d", interval="1h")
    if data_hourly.empty:
        return "NoData"
    if isinstance(data_hourly.columns, pd.MultiIndex):
        data_hourly.columns = data_hourly.columns.get_level_values(0)
    data_hourly.dropna(inplace=True)
    for _, row in data_hourly.iterrows():
        high, low = float(row["High"]), float(row["Low"])
        if low <= stoploss_price:
            return "FAIL"
        if high >= target_price:
            return "PASS"
    return "NoHit"

# --- Backtest strategy ---
def run_strategy(ticker, allowed_nakshatras):
    try:
        data_daily = yf.download(ticker, period="2y", interval="1d")
        if data_daily.empty:
            return []
        if isinstance(data_daily.columns, pd.MultiIndex):
            data_daily.columns = data_daily.columns.get_level_values(0)
        data_daily.dropna(inplace=True)
        data_daily["ATR"] = (data_daily["High"] - data_daily["Low"]).rolling(14).mean()
        data_daily["SMA20"] = data_daily["Close"].rolling(20).mean()
        data_daily["SMA50"] = data_daily["Close"].rolling(50).mean()
        data_daily = add_pivots(data_daily)
    except Exception:
        return []

    trades = []
    for i in range(50, len(data_daily)-1):
        o,h,l,c = data_daily.iloc[i][["Open","High","Low","Close"]]
        atr = data_daily["ATR"].iloc[i]
        atr_green = (c>o and abs(c-o)>0.25*atr and data_daily["SMA20"].iloc[i]>data_daily["SMA50"].iloc[i])
        atr_red   = (c<o and abs(c-o)>0.25*atr and data_daily["SMA20"].iloc[i]<data_daily["SMA50"].iloc[i])
        piv, r1, s1 = data_daily.iloc[i][["Pivot","R1","S1"]]
        pivot_green = (c>o and abs(c-s1)<0.5*(h-l))
        pivot_red   = (c<o and abs(c-r1)<0.5*(h-l))
        daily_green = atr_green and pivot_green
        daily_red   = atr_red and pivot_red
        if not (daily_green or daily_red): continue

        entry_time = data_daily.index[i+1]
        entry_price = data_daily.iloc[i+1]["Open"]

        chart_obj = VedicHoroscopeData(entry_time.year, entry_time.month, entry_time.day,
                                       entry_time.hour, entry_time.minute, 0,
                                       latitude=28.4595, longitude=77.0266)
        chart = chart_obj.generate_chart()
        moon_nakshatra = chart_obj.get_moon_nakshatra(chart)
        if moon_nakshatra not in allowed_nakshatras:
            continue

        if daily_green:
            stoploss_price, target_price = s1, r1
            if target_price <= entry_price: continue
            outcome = check_target_stoploss(ticker, entry_time, target_price, stoploss_price)
            trades.append({"Ticker":ticker,"Color":"GREEN","Outcome":outcome})
        if daily_red:
            stoploss_price, target_price = r1, s1
            if target_price >= entry_price: continue
            outcome = check_target_stoploss(ticker, entry_time, target_price, stoploss_price)
            trades.append({"Ticker":ticker,"Color":"RED","Outcome":outcome})
    return trades

# --- Run scenarios (Set C only) ---
def run_with_nakshatras(allowed_list):
    all_trades = []
    for t in tickers:
        all_trades.extend(run_strategy(t, allowed_list))
    df = pd.DataFrame(all_trades)
    if df.empty:
        return pd.DataFrame()
    outcome_accuracy = df.groupby(["Ticker","Color","Outcome"]).agg(
        TotalTrades=("Outcome","count")
    ).reset_index()
    passrate = df.groupby(["Ticker","Color"])["Outcome"].apply(
        lambda x: (x=="PASS").sum()/len(x)*100
    ).reset_index(name="PassRate%")
    return outcome_accuracy.merge(passrate, on=["Ticker","Color"], how="left")

# --- Tickers (shortened for demo) ---
tickers = [
    "AUROPHARMA.NS","AXISCADES.NS","BALAMINES.NS","BBTC.NS","BHARATRAS.NS","BIKAJI.NS","BORORENEW.NS","BSE.NS","CAMS.NS","CDSL.NS","CENTURYTEX.NS",
    "CHALET.NS","CHEMPLASTS.NS","CHENNPETRO.NS","CHOLAHLDNG.NS","CONCOR.NS","CSBBANK.NS","CYIENT.NS","DELTACORP.NS","DEVYANI.NS","DHANUKA.NS",
    "DISHTV.NS","EASEMYTRIP.NS","EMAMILTD.NS","ENDURANCE.NS","ENGINERSIN.NS","EPL.NS","EXIDEIND.NS","FACT.NS","FDC.NS","FINPIPE.NS","FIVESTAR.NS",
    "FLUOROCHEM.NS","GABRIEL.NS","GHCL.NS","GLAXO.NS","GMMPFAUDLR.NS","GOACARBON.NS","GODFRYPHLP.NS","GRANULES.NS","GRAPHITE.NS","GRSE.NS","GSFC.NS",
    "GULFOILLUB.NS","HAPPSTMNDS.NS","HINDCOPPER.NS","HINDZINC.NS","IBREALEST.NS","IBULHSGFIN.NS","ICEMAKE.NS","IIFL.NS","INDUSTOWER.NS","INOXGREEN.NS",
    "INOXLEISUR.NS","IOB.NS","IRB.NS","IRCON.NS","ISEC.NS","ITDC.NS","JAMNAAUTO.NS","JISLJALEQS.NS","JPASSOCIAT.NS","JSWENERGY.NS","JUBLPHARMA.NS",
    "KCP.NS","KEC.NS","KOLTEPATIL.NS","MAHLOG.NS","MAHSCOOTER.NS","MAPMYINDIA.NS","MASTEK.NS","MAZDOCK.NS","MIRZAINT.NS","MOLDTKPAC.NS","MONARCH.NS",
    "MSTCLTD.NS","MUKANDLTD.NS","NDTV.NS","NEULANDLAB.NS","PAGEIND.NS","PCBL.NS","PNBHOUSING.NS","PSPPROJECT.NS","PTC.NS","RALLIS.NS","RATNAMANI.NS",
    "RAYMOND.NS","REDINGTON.NS","RELAXO.NS","ROSSARI.NS","ROUTE.NS","RVNL.NS","SADBHAV.NS","SEQUENT.NS","SHYAMMETL.NS","SKFINDIA.NS","SPTL.NS",
    "SUDARSCHEM.NS","SUMICHEM.NS","SUNCLAYLTD.NS","SUVENPHAR.NS","SUZLON.NS","TANLA.NS","TINPLATE.NS","TRIDENT.NS","TV18BRDCST.NS","UNICHEMLAB.NS",
    "UTIAMC.NS","VISHNU.NS","WELCORP.NS","ZENSARTECH.NS","ATUL.NS","BASF.NS","BAYERCROP.NS","AARTIDRUGS.NS","AAVAS.NS","VINYLINDIA.NS","PFIZER.NS",
    "SCHAEFFLER.NS","SONATSOFTW.NS","STARHEALTH.NS","TATAINVEST.NS","TATAMETALI.NS","TATAMTRDVR.NS","TATASTLLP.NS"]

# Scenario set C
set_C = ["Uttarabhadrapada","Anuradha","Pushya"]

# Run only set C
result_C = run_with_nakshatras(set_C).rename(columns={"PassRate%":"PassRate_C","TotalTrades":"Trades_C"})

# Print backtest results
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)
print("=== Backtest Results (Set C) ===")
print(result_C.to_string(index=False))
# --- Future Signal Generator ---
def generate_future_signals(ticker, allowed_nakshatras, days_ahead=20):
    # Download last 2 years of daily data
    data_daily = yf.download(ticker, period="2y", interval="1d")
    if isinstance(data_daily.columns, pd.MultiIndex):
        data_daily.columns = data_daily.columns.get_level_values(0)
    data_daily.dropna(inplace=True)

    # Indicators
    data_daily["ATR"] = (data_daily["High"] - data_daily["Low"]).rolling(14).mean()
    data_daily["SMA20"] = data_daily["Close"].rolling(20).mean()
    data_daily["SMA50"] = data_daily["Close"].rolling(50).mean()
    data_daily = add_pivots(data_daily)

    # Use last available candle as base
    last_row = data_daily.iloc[-1]
    base_date = data_daily.index[-1]
    future_signals = []

    # Loop through future days
    for d in range(1, days_ahead+1):
        future_date = base_date + pd.Timedelta(days=d)

        # Horoscope check
        chart_obj = VedicHoroscopeData(future_date.year, future_date.month, future_date.day,
                                       9, 0, 0, latitude=28.4595, longitude=77.0266)
        chart = chart_obj.generate_chart()
        moon_nakshatra = chart_obj.get_moon_nakshatra(chart)

        if moon_nakshatra not in allowed_nakshatras:
            future_signals.append({"Ticker":ticker,"Date":future_date.date(),"Signal":"SKIP"})
            continue

        # Apply same ATR + Pivot logic on last row
        atr_green = (last_row["Close"] > last_row["Open"] and 
                     abs(last_row["Close"]-last_row["Open"]) > 0.25*last_row["ATR"] and 
                     last_row["SMA20"] > last_row["SMA50"])
        atr_red = (last_row["Close"] < last_row["Open"] and 
                   abs(last_row["Close"]-last_row["Open"]) > 0.25*last_row["ATR"] and 
                   last_row["SMA20"] < last_row["SMA50"])
        pivot_green = (last_row["Close"] > last_row["Open"] and 
                       abs(last_row["Close"]-last_row["S1"]) < 0.5*(last_row["High"]-last_row["Low"]))
        pivot_red = (last_row["Close"] < last_row["Open"] and 
                     abs(last_row["Close"]-last_row["R1"]) < 0.5*(last_row["High"]-last_row["Low"]))

        if atr_green and pivot_green:
            signal = "GREEN"
        elif atr_red and pivot_red:
            signal = "RED"
        else:
            signal = "NEUTRAL"

        future_signals.append({"Ticker":ticker,"Date":future_date.date(),"Signal":signal})

    return pd.DataFrame(future_signals)


# --- Example run for Reliance ---
future_df = generate_future_signals(tickers, set_C, days_ahead=20)

print("\n=== Future Signals (Set C) ===")
print(future_df.to_string(index=False))
