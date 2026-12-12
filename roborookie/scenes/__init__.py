"""RoboRookie photorealistic domestic task scenes (all 5 tasks)."""
from roborookie.scenes.cabinet_gold import build_cabinet_gold_scene
from roborookie.scenes.cat_litter import build_cat_litter_scene
from roborookie.scenes.foam_parcel import build_foam_parcel_scene
from roborookie.scenes.valet_tokens import build_valet_tokens_scene
from roborookie.scenes.fruit_basket import build_fruit_basket_scene

SCENE_BUILDERS = {
    "cabinet_gold": build_cabinet_gold_scene,
    "cat_litter": build_cat_litter_scene,
    "foam_parcel": build_foam_parcel_scene,
    "valet_tokens": build_valet_tokens_scene,
    "fruit_basket": build_fruit_basket_scene,
}
