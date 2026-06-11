import xarray as xr
import numpy as np

# loading the files (SSMI6 and SPEI6)
spei_file = r"C:\Users\USER\Desktop\GLDAS\spei6_africa.nc"
ssmi_file = r"C:\Users\USER\Desktop\GLDAS\SSMI6_Africa_02_1985_2024.nc"

# loading the datasets
ds_spei = xr.open_dataset(spei_file)
ds_ssmi = xr.open_dataset(ssmi_file)

spei = ds_spei["spei_6"]
ssmi = list(ds_ssmi.data_vars.values())[0]

# aligning the time in both files
common_time = np.intersect1d(spei.time.values, ssmi.time.values)

spei = spei.sel(time=common_time).transpose("lat", "lon", "time")
ssmi = ssmi.sel(time=common_time).transpose("lat", "lon", "time")

# defining hydroclimatic states
SPEI_dry = spei <= -1
SM_dry   = ssmi <= -1

# defining the lags
max_lag = 12

lat_size, lon_size, time_size = spei.shape

# output array: (lat, lon, lag)
soil_to_atm = np.full((lat_size, lon_size, max_lag), np.nan)

# computation
for i in range(lat_size):
    for j in range(lon_size):

        sm_series = SM_dry[i, j, :].values
        spei_series = SPEI_dry[i, j, :].values

        if np.all(np.isnan(sm_series)) or np.all(np.isnan(spei_series)):
            continue

        for k in range(1, max_lag + 1):
            
            sm_t = sm_series[:-k]
            spei_future = spei_series[k:]

            valid = ~np.isnan(sm_t) & ~np.isnan(spei_future)

            if valid.sum() > 100:
                denom = sm_t[valid].sum()
                if denom > 0:
                    soil_to_atm[i, j, k-1] = (
                        (sm_t[valid] & spei_future[valid]).sum()
                        / denom
                    )

# converting to xarray
lags = np.arange(1, max_lag + 1)

soil_to_atm_xr = xr.DataArray(
    soil_to_atm,
    coords=[spei.lat, spei.lon, lags],
    dims=["lat", "lon", "lag"],
    name="soil_to_atm"
)

#saving output
out = xr.Dataset({
    "soil_to_atm": soil_to_atm_xr
})

out.to_netcdf(
    r"C:\Users\USER\Desktop\GLDAS\lagged_coupling_soil_atm_only.nc",
    encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars}
)
