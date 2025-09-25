import torch
import torch.nn.functional as F
import numpy as np
import data.util as Util

# #torch.rand()
# dummy_array = torch.rand((1,171,151),dtype=torch.float32)

# # print(dummy_array.size())
# c, size_x, size_y = dummy_array.size()

def create_dataset_from_scene(input_tensor):
    
    n, c, size_x, size_y = input_tensor.size()
    pad_x = 0
    pad_y = 0
    if int(size_x) % 60 != 0:
        for index in range(1,60):
            if (int(size_x) + index) % 60 == 0:
                pad_x = index
                break
    if int(size_y) % 60 != 0:
        for index in range(1,60):
            if (int(size_y) + index) % 60 == 0:
                pad_y = index
                break

#print(pad_x, pad_y)
    if pad_x % 2 == 0 and pad_y % 2 == 0:
        input_tensor = F.pad(input_tensor, (int(pad_y/2), int(pad_y/2), int(pad_x/2), int(pad_x/2)), "reflect")

    elif pad_x % 2 == 0 and pad_y % 2 != 0:
        input_tensor = F.pad(input_tensor, (pad_y, 0, int(pad_x/2), int(pad_x/2)), "reflect")

    elif pad_x % 2 != 0 and pad_y % 2 == 0:
        input_tensor = F.pad(input_tensor, (int(pad_y/2), int(pad_y/2), 0, pad_x), "reflect")

    else:
        input_tensor = F.pad(input_tensor, (0, pad_y, 0, pad_x), "reflect")

    #print("Tensor: ", input_tensor.shape)
    #print(dummy_array[0])

    patches = torch.stack(torch.chunk(input_tensor, int(input_tensor.shape[2]/60), dim=2))
    patches = patches.view(patches.shape[0]*patches.shape[1], patches.shape[2], patches.shape[3], patches.shape[4])
    
    #print("Patches: ", patches.shape)

    patches = torch.stack(torch.chunk(patches, int(patches.shape[3]/60), dim=3))

   # print("Patches: ", patches.shape, len(patches))
    patches = patches.view(patches.shape[0]*patches.shape[1], patches.shape[2], patches.shape[3], patches.shape[4])
# print(patches.shape)
# print(patches[0], patches[8])
    #print("Patches: ", patches.shape, len(patches))

    # patches[:,0,:,:] = (patches[:,0,:,:] - 31) / (1583 - 31)
    # patches[:,1,:,:] = (patches[:,1,:,:] - 43) / (1973 - 43)
    # patches[:,2,:,:] = (patches[:,2,:,:] - 25) / (2225 - 25)
    # patches[:,3,:,:] = (patches[:,3,:,:] - 83) / (4553 - 83)

    upsample_patches = torch.nn.Upsample(size = (192, 192), mode="bicubic")

    patches_up = upsample_patches(patches)

    [patches_up] = Util.transform_augment([patches_up], split="val", min_max=(-1, 1))

    print("SR: ", patches_up.shape)

    return {"SR": patches_up, "LR": input_tensor}
# Inference

# Stitching back together

