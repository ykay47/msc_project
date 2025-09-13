import os
import pickle

load_dir = "path/to/the/data/"

def explore_data_structure(file_name):
    """Explore the structure of a single pickle file."""
    with open(os.path.join(load_dir, file_name), 'rb') as handle:
        data = pickle.load(handle)
    print("Data Structure:")
    for key, value in data.items():
        print(f"Key: '{key}', Type: {type(value)}")
        if isinstance(value, (list, tuple)):
            print(f"Length: {len(value)}, First element type: {type(value[0]) if value else 'Empty'}")
        elif isinstance(value, str):
            print(f"Value: '{value}'")
        elif isinstance(value, (int, float)):
            print(f"Value: {value}")

def check_multiple_files(file_names):
    """Check structure across multiple files."""
    for filename in file_names:
        try:
            with open(os.path.join(load_dir, filename), 'rb') as handle:
                data = pickle.load(handle)
            print(f"\nFile: {filename}")
            print(f"Patient: {data.get('patient', 'N/A')}")
            print(f"Slice: {data.get('slice', 'N/A')}")
            print(f"Label: {data.get('label', 'N/A')}")
        except FileNotFoundError:
            print(f"File not found: {filename}")

def explore_dataset(load_dir, target_patient=None):
    """Explore overall dataset: unique patients and slices."""
    files = [f for f in os.listdir(load_dir) if f.endswith('.pickle')]
    patients = []
    slices_dict = {}
    for file in files:
        with open(os.path.join(load_dir, file), 'rb') as f:
            data = pickle.load(f)
        patient = data.get('patient')
        slice_ = data.get('slice')
        if patient:
            patients.append(patient)
            if patient not in slices_dict:
                slices_dict[patient] = set()
            if slice_:
                slices_dict[patient].add(slice_)
    unique_patients = set(patients)
    print("\nUnique patients available:", unique_patients)
    if target_patient:
        print(f"\nSlices for selected patient '{target_patient}': {sorted(slices_dict.get(target_patient, []))}")
    else:
        for patient in unique_patients:
            print(f"\nPatient {patient}: slices {sorted(slices_dict.get(patient, []))}")

# example ways to use the functions above
explore_data_structure('E11971_MYH7E11971_18_SC2_NABL_99.pickle')
check_multiple_files(['E10615_MYH7E10615_03_SC2_3.pickle', 'E10615_MYH7E10615_03_SC2_4.pickle'])
explore_dataset(load_dir, target_patient='E10615_MYH7')