"""
Polymer Property Prediction Model - SIMPLIFIED VERSION
=======================================================
This model predicts polymer properties from SMILES notation using RDKit and Machine Learning.
It can identify the closest matching polymer from the dataset and predict properties for new polymers.

USAGE:
    python polymer_prediction_model_simple.py
    
Then enter SMILES notation when prompted to get predictions and similar polymers.
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, rdMolDescriptors
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings('ignore')

class PolymerPredictionModel:
    """A comprehensive model for polymer property prediction from SMILES notation."""
    
    def __init__(self, csv_file='polymers_descriptors.csv'):
        """Initialize the model and load data."""
        print("="*80)
        print("POLYMER PROPERTY PREDICTION MODEL")
        print("="*80)
        print("\nLoading dataset...")
        
        self.df = pd.read_csv(csv_file)
        print(f"✓ Loaded {len(self.df)} polymers from dataset")
        
        # Property columns to predict
        self.property_columns = ['YM', 'rho', 'Cp', 'Td', 'Tg', 'Tm']
        
        # Property units
        self.property_units = {
            'YM': 'MPa',      # Young's Modulus
            'rho': 'g/cm³',   # Density
            'Cp': 'J/(g·K)',  # Heat Capacity
            'Td': 'K',        # Decomposition Temperature
            'Tg': 'K',        # Glass Transition Temperature
            'Tm': 'K'         # Melting Temperature
        }
        
        # Property full names
        self.property_names = {
            'YM': "Young's Modulus",
            'rho': 'Density',
            'Cp': 'Heat Capacity',
            'Td': 'Decomposition Temperature',
            'Tg': 'Glass Transition Temperature',
            'Tm': 'Melting Temperature'
        }
        
        # Models for each property
        self.models = {}
        self.scalers = {}
        
        # For finding similar polymers
        self.nn_model = None
        self.feature_scaler = None
        
        # Store processed features
        self.X_features = None
        self.n_features = None
        
    def smiles_to_features(self, smiles):
        """
        Convert SMILES notation to molecular features using RDKit.
        
        Args:
            smiles: SMILES string
            
        Returns:
            numpy array of molecular features
        """
        try:
            # Preprocess polymer SMILES: replace wildcard atoms [*] with [H]
            processed_smiles = smiles.replace('[*]', '[H]')
            
            mol = Chem.MolFromSmiles(processed_smiles)
            if mol is None:
                return None
            
            # Calculate molecular descriptors
            features = []
            
            # Use only the most stable and common descriptors
            try:
                features.append(float(Descriptors.MolWt(mol)))
            except:
                features.append(0.0)
            
            try:
                features.append(float(Descriptors.MolLogP(mol)))
            except:
                features.append(0.0)
            
            try:
                features.append(float(Descriptors.TPSA(mol)))
            except:
                features.append(0.0)
            
            try:
                features.append(float(rdMolDescriptors.CalcNumHBD(mol)))
            except:
                features.append(0.0)
            
            try:
                features.append(float(rdMolDescriptors.CalcNumHBA(mol)))
            except:
                features.append(0.0)
            
            try:
                features.append(float(rdMolDescriptors.CalcNumRotatableBonds(mol)))
            except:
                features.append(0.0)
            
            try:
                features.append(float(rdMolDescriptors.CalcNumAromaticRings(mol)))
            except:
                features.append(0.0)
            
            try:
                features.append(float(rdMolDescriptors.CalcNumAliphaticRings(mol)))
            except:
                features.append(0.0)
            
            try:
                features.append(float(mol.GetNumHeavyAtoms()))
            except:
                features.append(0.0)
            
            try:
                features.append(float(rdMolDescriptors.CalcNumHeteroatoms(mol)))
            except:
                features.append(0.0)
            
            # Morgan fingerprint (circular fingerprint)
            try:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=128)
                fp_list = list(fp)
                features.extend(fp_list)
            except:
                features.extend([0] * 128)
            
            return np.array(features, dtype=np.float64)
            
        except:
            return None
    
    def prepare_data(self):
        """Prepare features and target variables from the dataset."""
        print("\n" + "="*80)
        print("PREPARING DATA")
        print("="*80)
        
        print("\nExtracting molecular features from SMILES...")
        features_list = []
        valid_indices = []
        
        for idx, smiles in enumerate(self.df['SMILES']):
            if idx % 1000 == 0:
                print(f"  Processing polymer {idx+1}/{len(self.df)}...", end='\r')
            
            features = self.smiles_to_features(smiles)
            if features is not None and len(features) > 0:
                features_list.append(features)
                valid_indices.append(idx)
        
        print(f"\n✓ Successfully processed {len(features_list)} polymers")
        
        if len(features_list) == 0:
            print("✗ ERROR: No valid polymers could be processed!")
            return False
        
        # Create feature matrix
        self.X_features = np.array(features_list, dtype=np.float64)
        self.df_valid = self.df.iloc[valid_indices].reset_index(drop=True)
        self.n_features = self.X_features.shape[1]
        
        print(f"✓ Feature matrix shape: {self.X_features.shape}")
        print(f"✓ Number of features per polymer: {self.n_features}")
        return True
        
    def train_models(self):
        """Train prediction models for each property."""
        print("\n" + "="*80)
        print("TRAINING PREDICTION MODELS")
        print("="*80)
        
        for prop in self.property_columns:
            print(f"\n📊 Training model for {prop}...")
            
            # Get target values (remove NaN)
            valid_mask = ~self.df_valid[prop].isna()
            X = self.X_features[valid_mask]
            y = self.df_valid[prop][valid_mask].values
            
            if len(X) < 10:
                print(f"  ⚠  Not enough data for {prop}, skipping...")
                continue
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train Gradient Boosting model
            model = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=4,
                random_state=42
            )
            
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_scaled)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            print(f"  ✓ R² Score: {r2:.4f}")
            print(f"  ✓ RMSE: {rmse:.4f}")
            
            # Store model and scaler
            self.models[prop] = model
            self.scalers[prop] = scaler
        
        print("\n✓ All models trained successfully!")
        
    def train_similarity_model(self):
        """Train nearest neighbors model for finding similar polymers."""
        print("\n" + "="*80)
        print("TRAINING SIMILARITY SEARCH MODEL")
        print("="*80)
        
        # Scale features for similarity search
        self.feature_scaler = StandardScaler()
        X_scaled = self.feature_scaler.fit_transform(self.X_features)
        
        # Train nearest neighbors
        self.nn_model = NearestNeighbors(n_neighbors=5, metric='euclidean')
        self.nn_model.fit(X_scaled)
        
        print("✓ Similarity search model ready!")
        
    def predict_properties(self, smiles):
        """Predict properties for a given SMILES notation."""
        features = self.smiles_to_features(smiles)
        if features is None:
            return None
        
        features = np.array(features, dtype=np.float64).reshape(1, -1)
        
        if features.shape[1] != self.n_features:
            return None
        
        predictions = {}
        for prop in self.property_columns:
            if prop in self.models:
                try:
                    X_scaled = self.scalers[prop].transform(features)
                    pred = self.models[prop].predict(X_scaled)[0]
                    predictions[prop] = float(pred)
                except:
                    pass
        
        return predictions
    
    def find_similar_polymers(self, smiles, n_neighbors=5):
        """Find the most similar polymers from the dataset."""
        features = self.smiles_to_features(smiles)
        if features is None:
            return None
        
        features = np.array(features, dtype=np.float64).reshape(1, -1)
        
        if features.shape[1] != self.n_features:
            return None
        
        X_scaled = self.feature_scaler.transform(features)
        distances, indices = self.nn_model.kneighbors(X_scaled, n_neighbors=n_neighbors)
        
        similar_polymers = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            polymer_info = {
                'rank': i + 1,
                'similarity_score': 100 * (1 - dist / (dist + 1)),
                'smiles': self.df_valid.iloc[idx]['SMILES'],
                'name': self.df_valid.iloc[idx]['NAME'],
                'properties': {}
            }
            
            for prop in self.property_columns:
                if prop in self.df_valid.columns:
                    val = self.df_valid.iloc[idx][prop]
                    if not pd.isna(val):
                        polymer_info['properties'][prop] = float(val)
            
            similar_polymers.append(polymer_info)
        
        return similar_polymers
    
    def analyze_polymer(self, smiles):
        """Complete analysis of a polymer from SMILES notation."""
        print("\n" + "="*80)
        print("POLYMER ANALYSIS")
        print("="*80)
        print(f"\nInput SMILES: {smiles}")
        
        # Validate SMILES
        processed = smiles.replace('[*]', '[H]')
        mol = Chem.MolFromSmiles(processed)
        if mol is None:
            print("\n✗ ERROR: Invalid SMILES notation!")
            return None
        
        print("✓ Valid SMILES notation")
        
        # Predict properties
        print("\n" + "-"*80)
        print("PREDICTED PROPERTIES")
        print("-"*80)
        
        predictions = self.predict_properties(smiles)
        if predictions:
            for prop, value in predictions.items():
                unit = self.property_units.get(prop, '')
                name = self.property_names.get(prop, prop)
                print(f"  {name:30s}: {value:10.4f} {unit}")
        else:
            print("  ⚠  Could not predict properties")
        
        # Find similar polymers
        print("\n" + "-"*80)
        print("MOST SIMILAR POLYMERS FROM DATABASE")
        print("-"*80)
        
        similar = self.find_similar_polymers(smiles, n_neighbors=5)
        if similar:
            for poly in similar:
                print(f"\n  Rank #{poly['rank']} - Similarity: {poly['similarity_score']:.2f}%")
                print(f"  Name: {poly['name']}")
                print(f"  SMILES: {poly['smiles'][:80]}...")
                print(f"  Properties:")
                for prop, value in poly['properties'].items():
                    unit = self.property_units.get(prop, '')
                    name = self.property_names.get(prop, prop)
                    print(f"    {name:30s}: {value:10.4f} {unit}")
        else:
            print("  ⚠  Could not find similar polymers")
        
        return {'predictions': predictions, 'similar_polymers': similar}


def main():
    """Main function to demonstrate the model."""
    
    # Initialize and train model
    # Use absolute path to find the CSV file in the same directory as the script
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, 'polymers_descriptors.csv')
    
    if not os.path.exists(csv_path):
        print(f"\n✗ Error: Could not find dataset at {csv_path}")
        print("Please make sure 'polymers_descriptors.csv' is in the same directory as this script.")
        return

    model = PolymerPredictionModel(csv_path)
    
    if not model.prepare_data():
        print("\n✗ Failed to prepare data. Exiting...")
        return
    
    model.train_models()
    model.train_similarity_model()
    
    print("\n" + "="*80)
    print("MODEL READY FOR PREDICTIONS!")
    print("="*80)
    
    # Interactive mode
    print("\n" + "="*80)
    print("INTERACTIVE PREDICTION MODE")
    print("="*80)
    print("\nYou can now enter SMILES notation to predict polymer properties.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    # Example polymers to try
    print("Example SMILES from dataset:")
    try:
        print("1. " + model.df['SMILES'].iloc[0])
        print("2. " + model.df['SMILES'].iloc[100])
        print("3. " + model.df['SMILES'].iloc[500])
    except:
        pass
    
    while True:
        print("\n" + "-"*80)
        smiles_input = input("\nEnter SMILES notation (or 'quit' to exit): ").strip()
        
        if smiles_input.lower() in ['quit', 'exit', 'q']:
            print("\n✓ Thank you for using the Polymer Prediction Model!")
            break
        
        if not smiles_input:
            continue
        
        # Analyze the polymer
        result = model.analyze_polymer(smiles_input)


if __name__ == "__main__":
    main()