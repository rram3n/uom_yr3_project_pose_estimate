import bpy
import numpy as np

obj_name = 'obj_000008'
obj = bpy.data.objects.get(obj_name)

if obj is not None:
    rotation_matrix = np.array(obj.matrix_world.to_3x3())
    translation_vector = np.array([obj.location.x, obj.location.y, obj.location.z])
    homogeneous_matrix = np.eye(4)
    homogeneous_matrix[:3, :3] = rotation_matrix
    homogeneous_matrix[:3, 3] = translation_vector
    print("Homogeneous Transformation Matrix for '{}':\n{}".format(obj_name, homogeneous_matrix))
else:
    print("Object '{}' not found in the current scene.".format(obj_name))
