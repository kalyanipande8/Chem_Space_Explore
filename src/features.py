import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

def generate_fingerprints(smiles_list, radius=2, n_bits=2048):
    """
    Generates Morgan fingerprints for a list of SMILES strings.
    """
    fps = []
    valid_indices = []
    
    for i, smile in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smile)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            arr = np.zeros((1,))
            DataStructs.ConvertToNumpyArray(fp, arr)
            fps.append(arr)
            valid_indices.append(i)
            
    return np.array(fps), valid_indices

def get_fingerprints_from_df(df, smiles_col='smiles'):
    from rdkit.Chem import DataStructs
    
    fps = []
    valid_indices = []
    
    for i, smile in enumerate(df[smiles_col]):
        mol = Chem.MolFromSmiles(smile)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            arr = np.zeros((0,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            fps.append(arr)
            valid_indices.append(i)
            
    return np.array(fps), valid_indices
