import os
import math
import requests
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq

def select_storage_tanks(required_volume, tank_df):
    selected_tanks = []
    remaining_volume = required_volume
    if tank_df.empty:
        return selected_tanks
    max_tank = tank_df.iloc[-1]
    if remaining_volume > max_tank["Capacity_m3"]:
        num_large = int(np.floor(remaining_volume / max_tank["Capacity_m3"]))
        selected_tanks.append({
            "Capacity_m3": max_tank["Capacity_m3"],
            "Height_m": max_tank["Height_m"],
            "Diameter_m": max_tank["Diameter_m"],
            "Count": num_large,
        })
        remaining_volume -= num_large * max_tank["Capacity_m3"]
    if remaining_volume > 0:
        for _, tank in tank_df.iterrows():
            if tank["Capacity_m3"] >= remaining_volume:
                selected_tanks.append({
                    "Capacity_m3": tank["Capacity_m3"],
                    "Height_m": tank["Height_m"],
                    "Diameter_m": tank["Diameter_m"],
                    "Count": 1,
                })
                break
    return selected_tanks


def doy_to_date(year, doy):
    return (datetime(year, 1, 1) + timedelta(days=doy - 1)).strftime("%Y%m%d")


def get_ghi_and_temperature(lat, lon, date_str):
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        "?parameters=ALLSKY_SFC_SW_DWN,T2M"
        "&community=RE"
        f"&latitude={lat}"
        f"&longitude={lon}"
        f"&start={date_str}"
        f"&end={date_str}"
        "&format=JSON"
    )
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    data = response.json()
    ghi = data["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"][date_str]
    temp = data["properties"]["parameter"]["T2M"][date_str]
    return ghi, temp


def get_10_year_average_ghi(lat, lon, doy, end_year=None):
    if end_year is None:
        end_year = datetime.now().year - 1
    ghi_values = []
    for year in range(end_year - 9, end_year + 1):
        date_str = doy_to_date(year, doy)
        try:
            ghi, _ = get_ghi_and_temperature(lat, lon, date_str)
            ghi_values.append(ghi)
        except Exception:
            continue
    avg_ghi = sum(ghi_values) / len(ghi_values) if ghi_values else None
    return avg_ghi, ghi_values


def compute_results(inputs, curves, meta, crop_demand, tank_df):
    try:
        match = crop_demand[
            (crop_demand["Location"].str.lower() == inputs["location"].lower())
            & (crop_demand["Crop_type"].str.lower() == inputs["crop"].lower())
        ]
        if match.empty:
            return None, "No matching crop demand found for location/crop."

        daily_water_demand_mm = float(match["Max_demand_mm_day"].iloc[0])
        doy = int(match["count_of_days"].iloc[0])
        water_req_m3_day = daily_water_demand_mm * inputs["area_m2"] * 0.001
        tank_volume_m3 = water_req_m3_day * 1.0 * 1.1
        selected_tanks = select_storage_tanks(tank_volume_m3, tank_df)
        calculated_tank_height = selected_tanks[0]["Height_m"] if selected_tanks else 0

        latitude = inputs["latitude"]
        longitude = inputs["longitude"]
        N = doy
        deg2rad = math.pi / 180
        phi = latitude * deg2rad
        delta = 23.45 * math.sin(deg2rad * (360 * (284 + N) / 365))
        delta_rad = delta * deg2rad
        omega_s = math.acos(-math.tan(phi) * math.tan(delta_rad))
        omega_s_deg = omega_s / deg2rad
        S = (2 / 15) * omega_s_deg
        I_o = 1.367
        rho_ground = 0.16
        NOCT = 45
        eta_ref = 0.15
        T_ref = 25
        beta_t = 0.0045
        theta_i = 0
        Inv_loss_pct = 0.22

        H_0 = (
            (24 / math.pi) * I_o *
            (1 + 0.033 * math.cos(deg2rad * (360 * N / 365))) *
            (
                omega_s * math.sin(phi) * math.sin(delta_rad) +
                math.cos(phi) * math.cos(delta_rad) * math.sin(omega_s)
            )
        )
        avg_ghi, yearly_ghi = get_10_year_average_ghi(latitude, longitude, doy)
        if avg_ghi is None:
            avg_ghi = H_0
        try:
            _, T_a = get_ghi_and_temperature(latitude, longitude, doy_to_date(datetime.now().year - 1, doy))
        except Exception:
            T_a = 25

        K_t = avg_ghi / H_0 if H_0 != 0 else 0
        K_d = 1 - 1.3 * K_t
        H_dh = K_d * avg_ghi
        H_bh = avg_ghi - H_dh
        theta_z = math.acos(math.sin(delta_rad) * math.sin(phi) + math.cos(delta_rad) * math.cos(phi))
        R_b = math.cos(theta_i) / math.cos(theta_z)
        I_h = avg_ghi / S if S != 0 else 0
        I_dh = K_d * I_h
        I_bh = I_h - I_dh
        R_d = (1 + math.cos(theta_z)) / 2
        R_g = (1 - math.cos(theta_z)) / 2
        I_t = I_bh * R_b + I_dh * R_d + I_h * R_g * rho_ground
        T_c = T_a + ((NOCT - 25) / 800) * I_t * 1000
        eta_c = eta_ref * (1 - beta_t * (T_c - T_ref))
        H_t_daily = H_bh * R_b + H_dh * R_d + avg_ghi * rho_ground * R_g
        if H_t_daily <= 0:
            H_t_daily = H_0
        PV_area = (inputs["pv_length_cm"] / 100) * (inputs["pv_width_cm"] / 100)
        E_p = H_t_daily * eta_c * (1 - Inv_loss_pct) * PV_area

        pipe_diameters_mm = [32, 40, 50, 63, 75]
        epsilon_mm = 0.0015
        sigma_K = 1.6
        g = 9.81
        rho_f = 1000
        mu = 1e-3
        max_pvc_velocity = 1.5

        results = []
        plot_info = []
        for d_mm in pipe_diameters_mm:
            d = d_mm / 1000
            area_pipe = math.pi * d**2 / 4
            velocity = max_pvc_velocity
            max_flow_m3s = velocity * area_pipe
            max_flow_m3ph = max_flow_m3s * 3600
            Re = (rho_f * velocity * d) / mu
            epsilon = epsilon_mm / 1000
            f = 0.25 / (math.log10((epsilon / (3.7 * d)) + (5.74 / (Re**0.9))))**2
            pipe_length = inputs["lift_head_m"] + calculated_tank_height
            K = ((4 * f * pipe_length / d) + sigma_K) * 8 / (math.pi**2 * d**4 * g)
            for pump in meta.loc[meta["Pipe_Diameter_mm"] == d_mm, "Pump_Model"].unique():
                pump_data = curves[curves["Pump_Model"] == pump]
                if len(pump_data) < 3:
                    continue
                Qp = pump_data["Flow_m3ph"].values
                Hp = pump_data["Head_m"].values
                etap = pump_data["Efficiency_pct"].values
                powerp = pump_data.get("Rated_Power_kW", pd.Series([np.nan] * len(Qp))).values
                H_interp = interp1d(Qp, Hp, kind='cubic', bounds_error=False, fill_value='extrapolate')
                eta_interp = interp1d(Qp, etap, kind='cubic', bounds_error=False, fill_value='extrapolate')
                power_interp = interp1d(Qp, powerp, kind='cubic', bounds_error=False, fill_value='extrapolate')
                try:
                    Q_op = brentq(
                        lambda Q: H_interp(Q) - (inputs["lift_head_m"] + K * (Q / 3600)**2),
                        Qp.min(), Qp.max()
                    )
                except Exception:
                    continue
                H_op = float(H_interp(Q_op))
                eta_op = float(eta_interp(Q_op))
                eta_max = float(np.nanmax(etap)) if etap.size else 1.0
                eta_op_capped = min(eta_op, eta_max)
                efficiency_ratio = min((eta_op_capped / eta_max) * 100 if eta_max != 0 else 0, 100.0)
                power_kw = float(power_interp(Q_op))
                Q_op_float = float(Q_op)
                if efficiency_ratio > 90 and Q_op_float <= max_flow_m3ph:
                    min_operating_duration_h = water_req_m3_day / Q_op_float if Q_op_float > 0 else np.nan
                    min_pv_panel_qty = np.ceil(power_kw * min_operating_duration_h / E_p) if (E_p > 0 and min_operating_duration_h > 0) else np.nan
                    if min_operating_duration_h <= 8:
                        results.append({
                            "Pump_Model": str(pump),
                            "Pipe_Diameter_mm": float(d_mm),
                            "Operating_Flow_m3ph": Q_op_float,
                            "Operating_Head_m": H_op,
                            "Operating_Efficiency_pct": float(eta_op_capped),
                            "Operating_Power_kW": power_kw,
                            "Min_Operating_Duration_h_per_day": float(min_operating_duration_h),
                            "Min_PV_Panel_Qty": float(min_pv_panel_qty),
                        })
                        plot_info.append({
                            "Pump_Model": str(pump),
                            "Pipe_Diameter_mm": float(d_mm),
                            "Qp": Qp,
                            "Hp": Hp,
                            "eta": etap,
                            "H_interp": H_interp,
                            "eta_interp": eta_interp,
                            "Q_op": Q_op_float,
                            "H_op": H_op,
                            "eta_op": eta_op_capped,
                            "K": K,
                        })
        return pd.DataFrame(results), "OK", plot_info, selected_tanks
    except Exception as ex:
        return None, f"Error: {ex}", [], []


def launch_ui():
    root = tk.Tk()
    root.title("Simple Pump System Sizing")
    root.geometry("1020x760")
    root.configure(bg="#f0f0f0")

    # Configure ttk styles with light colors
    style = ttk.Style()
    style.theme_use('clam')
    style.configure('Input.TLabelframe', background='#e8f4f8', fieldbackground='#e8f4f8')
    style.configure('Input.TLabelframe.Label', background='#e8f4f8', foreground='#003d5c')
    style.configure('Button.TFrame', background='#fff8e1')
    style.configure('Data.TFrame', background='#f0f4f8')
    style.configure('Curves.TLabelframe', background='#e8f8e8', fieldbackground='#e8f8e8')
    style.configure('Curves.TLabelframe.Label', background='#e8f8e8', foreground='#003d00')

    frame_inputs = ttk.LabelFrame(root, text="Input Parameters", style='Input.TLabelframe')
    frame_inputs.pack(fill="x", padx=10, pady=6)

    labels = [
        ("Crop type", "crop"),
        ("PV length (cm)", "pv_length_cm"),
        ("Location", "location"),
        ("PV width (cm)", "pv_width_cm"),
        ("Area (m²)", "area_m2"),
        ("Lift head (m)", "lift_head_m"),
        ("Latitude", "latitude"),
        ("Longitude", "longitude"),
    ]
    entries = {}
    for i, (txt, key) in enumerate(labels):
        ttk.Label(frame_inputs, text=txt).grid(row=0, column=i * 2, sticky="w", padx=4, pady=4)
        e = ttk.Entry(frame_inputs, width=20)
        e.grid(row=0, column=i * 2 + 1, sticky="w", padx=4, pady=4)
        entries[key] = e

    defaults = {
        "location": "Hambantota",
        "crop": "Banana",
        "area_m2": "1000",
        "lift_head_m": "20",
        "pv_length_cm": "300",
        "pv_width_cm": "150",
        "latitude": "7",
        "longitude": "80",
    }
    for k, v in defaults.items():
        entries[k].insert(0, v)

    status = tk.StringVar(value="Ready")
    status_label = ttk.Label(root, textvariable=status, relief="sunken", anchor="w")
    status_label.pack(side="bottom", fill="x")

    btn_frame = ttk.Frame(root)
    btn_frame.pack(fill="x", padx=10, pady=6)

    tree_frame = ttk.Frame(root)
    tree_frame.pack(fill="both", expand=True, padx=10, pady=4)
    columns = [
        "Pump_Model", "Pipe_Diameter_mm", "Operating_Flow_m3ph", "Operating_Head_m", "Operating_Efficiency_pct", "Operating_Power_kW", "Min_Operating_Duration_h_per_day", "Min_PV_Panel_Qty"
    ]
    tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=5)
    for col in columns:
        tree.heading(col, text=col)
        if col == "Pump_Model":
            tree.column(col, width=35, minwidth=25)
        else:
            tree.column(col, width=120, minwidth=80)
    tree.pack(side="left", fill="both", expand=True)
    scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")

    text_frame = ttk.Frame(root)
    text_frame.pack(fill="x", padx=10, pady=4)
    text_output = tk.Text(text_frame, height=6, wrap="word")
    text_output.pack(side="left", fill="both", expand=True)
    text_scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=text_output.yview)
    text_output.configure(yscrollcommand=text_scrollbar.set)
    text_scrollbar.pack(side="right", fill="y")

    plot_frame = ttk.LabelFrame(root, text="Curves")
    plot_frame.pack(fill="both", expand=True, padx=10, pady=4)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax2 = ax.twinx()
    plot_canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    plot_canvas.get_tk_widget().pack(fill="both", expand=True)

    def calculate():
        try:
            inputs = {
                "location": entries["location"].get().strip(),
                "crop": entries["crop"].get().strip(),
                "area_m2": float(entries["area_m2"].get()),
                "lift_head_m": float(entries["lift_head_m"].get()),
                "pv_length_cm": float(entries["pv_length_cm"].get()),
                "pv_width_cm": float(entries["pv_width_cm"].get()),
                "latitude": float(entries["latitude"].get()),
                "longitude": float(entries["longitude"].get()),
            }
        except ValueError:
            messagebox.showerror("Invalid Input", "Numeric fields must be numbers.")
            return
        status.set("Calculating...")
        root.update_idletasks()

        results_df, msg, plot_info, selected_tanks = compute_results(inputs, launch_ui.curves, launch_ui.meta, launch_ui.crop_demand, launch_ui.tank_df)
        tree.delete(*tree.get_children())
        text_output.delete("1.0", "end")
        ax.clear()
        ax2.clear()
        plot_canvas.draw()
        if results_df is None:
            text_output.insert("end", msg + "\n")
            status.set("Error")
            return
        if results_df.empty:
            text_output.insert("end", "No results found matching filters.\n")
            status.set("No results")
            return
        for _, row in results_df.iterrows():
            tree.insert("", "end", values=[
                row.get("Pump_Model", ""),
                row.get("Pipe_Diameter_mm", ""),
                round(row.get("Operating_Flow_m3ph", 0), 2),
                round(row.get("Operating_Head_m", 0), 2),
                round(row.get("Operating_Efficiency_pct", 0), 2),
                round(row.get("Operating_Power_kW", 0), 2),
                round(row.get("Min_Operating_Duration_h_per_day", 0), 2),
                round(row.get("Min_PV_Panel_Qty", 0), 0),
            ])

        # Plot curves
        for info in plot_info:
            Qp = np.array(info["Qp"])
            Hp = np.array(info["Hp"])
            eta = np.array(info["eta"])
            K = info["K"]
            d_mm = info["Pipe_Diameter_mm"]
            model = info["Pump_Model"]
            Q_op = info["Q_op"]
            H_op = info["H_op"]
            Q_sys = np.linspace(0, max(Qp.max(), Q_op) * 1.2, 200)
            H_sys = inputs["lift_head_m"] + K * (Q_sys / 3600) ** 2
            ax.plot(Q_sys, H_sys, '--', label=f"System {d_mm}mm")
            ax.plot(Qp, Hp, '-', label=f"{model} curve")
            ax.plot(Q_op, H_op, 'o', label=f"{model} op")
            ax2.plot(Qp, eta, ':', label=f"{model} eff")

        ax.set_xlabel('Flow (m3/h)')
        ax.set_ylabel('Head (m)')
        ax2.set_ylabel('Efficiency (%)')
        ax2.yaxis.set_label_position('right')
        ax2.yaxis.set_label_coords(1.02, 0.5)
        ax.set_ylim(0, max([info["H_op"] for info in plot_info] + [100]))
        ax.set_title('Pump/System Curves')
        ax.grid(True)
        ax.legend(loc='upper left', fontsize='x-small')
        ax2.legend(loc='upper right', fontsize='x-small')
        plot_canvas.draw()

        # Calculate total number of storage tanks and total capacity
        total_tanks = sum(tank["Count"] for tank in selected_tanks)
        total_capacity = sum(tank["Capacity_m3"] * tank["Count"] for tank in selected_tanks)
        
        text_output.insert("end", f"1. Calculated {len(results_df)} pump options.\n")
        text_output.insert("end", f"2. Total capacity of storage: {total_capacity} m³\n")
        text_output.insert("end", f"3. Number of calculated storage tanks: {total_tanks}\n")
        
        # Display storage tank details
        if selected_tanks:
            text_output.insert("end", "\nStorage Tank Details:\n")
            for tank in selected_tanks:
                text_output.insert("end", f"  - Capacity: {tank['Capacity_m3']} m³, Height: {tank['Height_m']} m, Diameter: {tank['Diameter_m']} m, Quantity: {tank['Count']}\n")
        
        status.set("Done")

    btn_calc = ttk.Button(btn_frame, text="Calculate", command=calculate)
    btn_calc.pack(side="left", padx=6)
    btn_quit = ttk.Button(btn_frame, text="Quit", command=root.destroy)
    btn_quit.pack(side="left", padx=6)

    root.mainloop()


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    try:
        curves = pd.read_excel(os.path.join(base, "Pump_Data.xlsx"), sheet_name="Pump_Curves")
        meta = pd.read_excel(os.path.join(base, "Pump_Data.xlsx"), sheet_name="Pump_Metadata")
        crop_demand = pd.read_excel(os.path.join(base, "Crop_water_demand.xlsx"), sheet_name="Crop_Demand")
        tank_df = pd.read_excel(os.path.join(base, "Crop_water_demand.xlsx"), sheet_name="Storage_Tank_Data")
        tank_df = tank_df.sort_values(by="Capacity_m3").reset_index(drop=True)
    except Exception as ex:
        tk.Tk().withdraw()
        messagebox.showerror("Data Load Error", f"Could not load Excel data: {ex}")
        return
    launch_ui.curves = curves
    launch_ui.meta = meta
    launch_ui.crop_demand = crop_demand
    launch_ui.tank_df = tank_df
    launch_ui()


if __name__ == "__main__":
    main()
