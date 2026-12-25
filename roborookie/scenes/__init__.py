"""RoboRookie photorealistic domestic task scenes (5 hidden-state + 2 high-precision tasks)."""
from roborookie.scenes.cabinet_gold import build_cabinet_gold_scene
from roborookie.scenes.cat_litter import build_cat_litter_scene
from roborookie.scenes.foam_parcel import build_foam_parcel_scene
from roborookie.scenes.valet_tokens import build_valet_tokens_scene
from roborookie.scenes.fruit_basket import build_fruit_basket_scene
from roborookie.scenes.luban_lock import build_luban_lock_scene
from roborookie.scenes.interlocked_claws import build_interlocked_claws_scene

SCENE_BUILDERS = {
    "cabinet_gold": build_cabinet_gold_scene,
    "cat_litter": build_cat_litter_scene,
    "foam_parcel": build_foam_parcel_scene,
    "valet_tokens": build_valet_tokens_scene,
    "fruit_basket": build_fruit_basket_scene,
    "luban_lock": build_luban_lock_scene,
    "interlocked_claws": build_interlocked_claws_scene,
}
