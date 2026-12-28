import pandas as pd
import rasterio
import numpy as np
import geopandas as gpd


def raster_samp(raster_path, vector_path, col_num_name=0, Sensor="EnMAP"):
    "required rasterio pandas and numpy"

    raster_dataset = rasterio.open(raster_path)
    # extract wavelength tags
    band_tags = raster_dataset.tags(0)
    wavelengths = []
    if Sensor == "EnMAP":
        for tag in band_tags.values():
            start = tag.find("(")
            end = tag.find(" nm)")
            if start != -1 and end != -1:
                wavelength = tag[start + 1 : end]
                wavelengths.append(float(wavelength))
        wavelengths.sort()

    if Sensor == "PRISMA":
        for tag in band_tags.values():
            start = tag.find("(")
            end = tag.find(" Nanometers")
            if start != -1 and end != -1:
                wavelength = tag[start + 1 : end]
                wavelengths.append(float(wavelength))
        wavelengths.sort()

    # import vector and correct for crs
    vector_data = gpd.read_file(vector_path)
    vector_crs = vector_data.crs

    # If the CRS of the vector data is different from the raster CRS, transform it
    if vector_crs != raster_dataset.crs:
        vector_data = vector_data.to_crs(raster_dataset.crs)

    sampled_arrays = []
    index_names = []

    # main sampling function
    for index, point in vector_data.iterrows():
        # Get the coordinates of the point
        try:
            if point["geometry"]:
                x, y = point["geometry"].x, point["geometry"].y
            else:
                # Handle the case where geometry is None
                print(f"Skipping row {index} due to missing geometry")
                continue
        except AttributeError:
            try:
                if point["geometry"].centroid:
                    x, y = point["geometry"].centroid.x, point["geometry"].centroid.y
                else:
                    # Handle the case where centroid is None
                    print(f"Skipping row {index} due to missing centroid")
                    continue
            except AttributeError:
                print(f"Skipping row {index} due to invalid geometry")
                continue

        # Check if the point falls within the raster extent
        if (
            x < raster_dataset.bounds.left
            or x > raster_dataset.bounds.right
            or y < raster_dataset.bounds.bottom
            or y > raster_dataset.bounds.top
        ):
            print(f"Skipping point {index+1}/{len(vector_data)}: Outside raster extent")
            continue  # Skip this point if it's outside the raster extent

        # Transform the point coordinates to pixel coordinates
        row, col = raster_dataset.index(x, y)

        # Read the full raster values at the given pixel coordinates
        pixel_values = raster_dataset.read(window=((row, row + 1), (col, col + 1)))

        # Append the sampled array to the list
        sampled_arrays.append(pixel_values.flatten())  # Flatten the array to 1D
        index_names.append(index)  # Add the index name to the list

    print(index_names)
    print(raster_dataset.tags)
    # putting everything in a pandas dataframe
    column_names = [f"{wavelengths[i]}" for i in range(raster_dataset.count)]

    name = vector_data.columns[col_num_name]

    df = pd.DataFrame(
        sampled_arrays,
        columns=[float(column_names[num]) for num in range(0, len(column_names))],
        index=[vector_data[name][num] for num in index_names],
    )

    # try:
    #     df = pd.DataFrame(
    #         sampled_arrays,
    #         columns=[float(column_names[num]) for num in range(0, len(column_names))],
    #         index=[vector_data["Plot"][num] for num in index_names],
    #     )
    # except KeyError:
    #     pass
    # try:
    #     df = pd.DataFrame(
    #         sampled_arrays,
    #         columns=[float(column_names[num]) for num in range(0, len(column_names))],
    #         index=[vector_data["plot"][num] for num in index_names],
    #     )
    # except KeyError:
    #     pass
    # try:
    #     df = pd.DataFrame(
    #         sampled_arrays,
    #         columns=[float(column_names[num]) for num in range(0, len(column_names))],
    #         index=[vector_data["Site Name"][num] for num in index_names],
    #     )
    # except:
    #     df = pd.DataFrame(
    #         sampled_arrays,
    #         columns=[float(column_names[num]) for num in range(0, len(column_names))],
    #         index=[vector_data["Id"][num] for num in index_names],
    #     )
    return df
