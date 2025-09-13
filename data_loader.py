import os
import pickle
import pandas as pd
import numpy as np
from feature_extractor import extract_graph_features
from utils import create_graph_and_check_crossings

def load_graphs(load_dir):
    # load all pickle files into graph set
    files = [f for f in os.listdir(load_dir) if f.endswith('.pickle')]
    graph_set = {}
    for j, file in enumerate(files):
        with open(os.path.join(load_dir, file), 'rb') as handle:
            graph_set[j] = pickle.load(handle)
    return graph_set

def extract_basic_features(graph_set):
    # extract basic fields into dataframe
    patients, slices, labels = [], [], []
    distance, density, area = [], [], []
    x, y, adj = [], [], []

    for g in graph_set.values():
        patients.append(g['patient'])
        slices.append(g.get('slice', None))
        labels.append(str(g.get('label', None)))
        distance.append(g.get('distance', 0))
        density.append(g.get('density', 0))
        x.append(g.get('centroid-0', 0))
        y.append(g.get('centroid-1', 0))
        adj.append(g.get('adj', None))
        area.append(g.get('area', 0))

    return pd.DataFrame({
        'patient': patients,
        'slice': slices,
        'label': labels,
        'distance': distance,
        'density': density,
        'x': x,
        'y': y,
        'area': area,
        'adj': adj
    })

def load_and_process_data(load_dir, target_patient=None, exclude_crossings=True):
    # load and filter graphs for patient, excluding crossings if specified
    print(f"Loading data for patient: {target_patient if target_patient else 'ALL'}")

    all_graphs = []
    crossing_count, processed_count = 0, 0

    files = [f for f in os.listdir(load_dir) if f.endswith('.pickle')]
    for fname in files:
        with open(os.path.join(load_dir, fname), 'rb') as f:
            graphs = pickle.load(f)

        for g in (graphs if isinstance(graphs, list) else [graphs]):
            if target_patient and g['patient'] != target_patient:
                continue

            processed_count += 1
            has_crossings = False

            if exclude_crossings and g.get('adj') is not None:
                _, _, crossings = create_graph_and_check_crossings(g['adj'])
                if len(crossings) > 0:
                    has_crossings = True
                    crossing_count += 1

            if exclude_crossings and has_crossings:
                continue

            all_graphs.append(g)

    # build basic dataframe
    df_basic = extract_basic_features({i: g for i, g in enumerate(all_graphs)})

    # print summary
    print("SUMMARY:")
    print(f"Total graphs for {target_patient}: {processed_count}")
    if exclude_crossings:
        print(f"Graphs with crossings excluded: {crossing_count}")
        print(f"Graphs used: {len(df_basic)}")
    else:
        print(f"Graphs used: {len(df_basic)}")

    return df_basic