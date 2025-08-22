import os
import json
import pandas as pd

class HeadCtSolver:
    def __init__(self, root='/home/beike/projects/def-armanfn/beike/dataset/medical/headct', label_file='/home/beike/projects/def-armanfn/beike/dataset/medical/headct/labels.csv'):
        self.root = root
        self.image_dir = os.path.join(root, 'head_ct/head_ct')  # Directory where images are stored
        self.meta_path = os.path.join(root, 'meta.json')
        self.label_file = label_file
        self.labels = self.load_labels()

    def load_labels(self):
        # Load the CSV file and strip whitespace from column names
        labels_df = pd.read_csv(self.label_file)
        labels_df.columns = labels_df.columns.str.strip()  # Remove extra spaces from column names
        print("Column names in labels.csv after stripping:", labels_df.columns)  # Debugging line
        
        # Format the `id` to zero-padded three-digit strings to match the image file names
        labels = {f"{str(row['id']).zfill(3)}.png": row['hemorrhage'] for _, row in labels_df.iterrows()}
        return labels

    def run(self):
        info = dict(train={}, test={})
        anomaly_samples = 0
        normal_samples = 0
        cls_info = []

        for img_name in os.listdir(self.image_dir):
            # Determine if the image is normal or abnormal based on the hemorrhage label
            label = self.labels.get(img_name, 0)  # Default to 0 if not found
            is_abnormal = True if label == 1 else False  # Convert label to anomaly indicator
            
            # Collect image information
            info_img = dict(
                img_path=f'head_ct/head_ct/{img_name}',
                mask_path="",
                cls_name='brain',  # Since your class is 'brain'
                specie_name="",  # Add empty specie_name field
                anomaly=1 if is_abnormal else 0,
            )
            cls_info.append(info_img)

            # Count samples
            if is_abnormal:
                anomaly_samples += 1
            else:
                normal_samples += 1

        # Add info for 'test' phase under 'brain' class
        info['test'] = {'brain': cls_info}

        # Save to JSON
        with open(self.meta_path, 'w') as f:
            json.dump(info, f, indent=4)
        
        # Print counts to verify correctness
        print('normal_samples:', normal_samples, 'anomaly_samples:', anomaly_samples)

if __name__ == '__main__':
    runner = HeadCtSolver(root='/home/beike/projects/def-armanfn/beike/dataset/medical/headct', label_file='/home/beike/projects/def-armanfn/beike/dataset/medical/headct/labels.csv')
    runner.run()
