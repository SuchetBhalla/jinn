import math
import pathlib
from enum import IntEnum
from struct import unpack
from typing import Any, Dict

class GGUFReader:
    # namespace
    class GGUFValueType(IntEnum):
        # desc: dtypes in the .gguf file
        # refer: enum gguf_type {
        # fpath: llama.cpp/ggml/include/gguf.h
        UINT8 = 0
        INT8 = 1
        UINT16 = 2
        INT16 = 3
        UINT32 = 4
        INT32 = 5
        FLOAT32 = 6
        BOOL = 7
        STRING = 8
        ARRAY = 9
        UINT64 = 10
        INT64 = 11
        FLOAT64 = 12

    class GGMLType(IntEnum):
        # desc: dtypes in the ggml engine
        # refer: enum ggml_type { 
        # fpath: llama.cpp/ggml/include/ggml.h
        F32 = 0
        F16 = 1
        """
        Q4_0 = 2
        Q4_1 = 3
        # 4 and 5 were removed/deprecated in older versions
        Q5_0 = 6
        Q5_1 = 7
        Q8_0 = 8
        Q8_1 = 9
        Q2_K = 10
        Q3_K = 11
        Q4_K = 12
        Q5_K = 13
        Q6_K = 14
        Q8_K = 15
        IQ2_XXS = 16
        IQ2_XS = 17
        IQ3_XXS = 18
        IQ1_S = 19
        IQ4_NL = 20
        IQ3_S = 21
        IQ2_S = 22
        IQ4_XS = 23
        """ 
        I8 = 24
        I16 = 25
        I32 = 26
        I64 = 27
        F64 = 28
        """
        IQ1_M = 29
        BF16 = 30
        """

    # dunder methods
    def __init__(self, fpath : pathlib.Path):
        self.fpath= None
        if not fpath.exists():
            assert False, 'ERROR: file not found'
        elif fpath.suffix != ".gguf":
            assert False, 'ERROR: the file\'s extension is not gguf'
        else:
            self.fpath= fpath
        
        self.f= None # file handler
        # constants
        self.MAX_N_DIMS= 2**30
        self.MAX_NE= 2**30
            
    def __repr__(self):
        return f'fpath: {self.fpath.name}'
    
    def __str__(self):
        return self.__repr__()

    # context manager
    def __enter__(self):
        self.f= open(self.fpath, "rb")
        # check: is this a .gguf file?
        magic= self.f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid file-type. Expected magic bytes 'GGUF', got '{magic.decode('ascii', errors='ignore')}'")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.f is not None:
            self.f.close()
        # False => propagate any exception to the caller
        return False

    # methods
    def read_string(self):
        str_length= unpack("<Q", self.f.read(8))[0]
        string= self.f.read(str_length).decode("utf-8", errors= "replace")
        return string
    
    def read_value(self, value_type : GGUFValueType) -> Any:
        if value_type == self.GGUFValueType.UINT8:
            return unpack("<B", self.f.read(1))[0]
        elif value_type == self.GGUFValueType.INT8:
            return unpack("<b", self.f.read(1))[0]
        elif value_type == self.GGUFValueType.UINT16:
            return unpack("<H", self.f.read(2))[0]
        elif value_type == self.GGUFValueType.INT16:
            return unpack("<h", self.f.read(2))[0]
        elif value_type == self.GGUFValueType.UINT32:
            return unpack("<I", self.f.read(4))[0]
        elif value_type == self.GGUFValueType.INT32:
            return unpack("<i", self.f.read(4))[0]
        elif value_type == self.GGUFValueType.UINT64:
            return unpack("<Q", self.f.read(8))[0]
        elif value_type == self.GGUFValueType.INT64:
            return unpack("<q", self.f.read(8))[0]
        elif value_type == self.GGUFValueType.FLOAT32:
            return unpack("<f", self.f.read(4))[0]
        elif value_type == self.GGUFValueType.FLOAT64:
            return unpack("<d", self.f.read(8))[0]
        elif value_type == self.GGUFValueType.BOOL:
            return unpack("<B", self.f.read(1))[0]
        elif value_type == self.GGUFValueType.STRING:
            return self.read_string()
        elif value_type == self.GGUFValueType.ARRAY:
            item_type= self.GGUFValueType(unpack("<I", self.f.read(4))[0])
            array_length= unpack("<Q", self.f.read(8))[0]
            return [self.read_value(item_type) for _ in range(array_length)] # recursive call
        else:
            raise ValueError(f"Unknown GGUF value type: {value_type}")
            
    def read_tensor_info(self) -> Dict[str, Any]:
        """Reads a single gguf_tensor_info_t struct from the file stream."""
        name = self.read_string()

        # Number of dimensions (n_dimensions)
        n_dims = unpack("<I", self.f.read(4))[0]
        assert n_dims <= self.MAX_N_DIMS, "n_dims > 2^30"

        # Dimension values (shape array)
        shape = [unpack("<Q", self.f.read(8))[0] for _ in range(n_dims)]
        assert math.prod(shape) <= self.MAX_NE, "n_dims > 2^30"

        # Data type enum value (ggml_type)
        raw_type = unpack("<I", self.f.read(4))[0]
        try:
            tensor_type = self.GGMLType(raw_type).name
        except ValueError:
            tensor_type = f"UNKNOWN ({raw_type})"

        # Offset to the raw binary weight data inside the tensor data section
        offset = unpack("<Q", self.f.read(8))[0]

        return {
            "name": name,
            "shape": shape,
            "type": tensor_type,
            "offset": offset,
        }

    def read_metadata(self) -> Dict[str, Any]:
        
        if self.f is None:
            print(f"Failed to open the file: '{self.fpath}'")
            return {}
        
        version= unpack("<I", self.f.read(4))[0]
        
        # version dependence
        if version in (2, 3):
            tensor_count, kv_count= unpack("<QQ", self.f.read(16))
        else:
            raise ValueError(f"Unsupported GGUF version: {version}")
        
        header_info= {"GGUF-version": version,
                     "Tensor-count": tensor_count,
                     "Metadata-count": kv_count}
        
        # 1. LLM's metadata
        metadata= {}
        for _ in range(kv_count):
            key= self.read_string()
            val_type= self.GGUFValueType(unpack("<I", self.f.read(4))[0])
            value= self.read_value(val_type)
            metadata[key]= value
            
        # 2. Tensors' metadata
        tensors: List[Dict[str, Any]] = [self.read_tensor_info() for _ in range(tensor_count)]

        # Save current position — this is where the padded raw weight data begins
        tensor_data_start_pos = self.f.tell()
        
        return {
        "header": header_info,
        "metadata": metadata,
        "tensors": tensors,
        "tensor_data_start_pos": tensor_data_start_pos,
    }

if __name__ == "__main__":
    fpath= pathlib.Path(input("Enter fpath: "))
    with GGUFReader(fpath) as f:
        print(f)
        metadata= f.read_metadata()

    assert metadata is not None, "Failed to read metadata from the .gguf file"
    print("1. header:", metadata["header"])
    print("2. metadata:")
    for i, (k, v) in enumerate(metadata["metadata"].items()):

        # Truncate long array prints for display clarity
        if isinstance(v, list):
            v= f"array of size: {len(v)}"

        print(f"{k}: {v}")