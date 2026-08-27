import json
import random
import string

def generate_uuid():
    """Генерирует 16-значный шестнадцатеричный UUID."""
    return ''.join(random.choices(string.hexdigits.lower(), k=16))

def create_sphere(x, y, z, radius):
    """Создает JSON-объект сферы."""
    uid = generate_uuid()
    sphere = {
        "name": f"Sphere_{int(x)}_{int(z)}",
        "transform": {
            "position": [float(x), float(y), float(z)],
            "rotation": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0]
        },
        "uuid": uid,
        "voxelNode": {"enabled": True, "expanded": False},
        "voxelPrimitive": {"kind": 0},
        "voxelSphere": {
            "blendMode": 0,
            "blendRadius": 0.0,
            "centreOffset": [0.0, 0.0, 0.0],
            "layerOrder": 0,
            "radius": float(radius)
        }
    }
    return sphere, uid

def create_operator(op_type, operand_a, operand_b, name="Union"):
    """Создает JSON-объект CSG-оператора, объединяющего два узла."""
    uid = generate_uuid()
    operator = {
        "name": name,
        "transform": {
            "position": [0.0, 0.0, 0.0],
            "rotation": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0]
        },
        "uuid": uid,
        "voxelNode": {"enabled": True, "expanded": False},
        "voxelOperator": {
            "blendRadius": 0.0,
            "op": op_type,
            "operandA": operand_a,
            "operandB": operand_b
        }
    }
    return operator, uid

def create_layer(content_uid):
    """Создает процедурный слой, ссылающийся на корень дерева."""
    uid = generate_uuid()
    layer = {
        "name": "Procedural Landscape Layer",
        "proceduralLayer": {
            "blendMode": 0,
            "blendRadius": 0.0,
            "content": content_uid,
            "layerOrder": 0
        },
        "transform": {
            "position": [0.0, 0.0, 0.0],
            "rotation": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0]
        },
        "uuid": uid,
        "voxelNode": {"enabled": True, "expanded": True}
    }
    return layer

def main():
    entities = []
    sphere_uuids = []
    
    # Настройки сетки
    start_pos = -1000
    end_pos = 1000
    step = 70
    radius = 100.0
    
    print("Генерация сфер...")
    # 1. Генерируем массив сфер
    for x in range(start_pos, end_pos + 1, step):
        for z in range(start_pos, end_pos + 1, step):
            sphere_obj, uid = create_sphere(x, 0, z, radius)
            entities.append(sphere_obj)
            sphere_uuids.append(uid)
            
    print(f"Создано {len(sphere_uuids)} сфер. Сборка бинарного дерева операторов...")
    
    # 2. Собираем сферы в бинарное дерево
    # op: 0 - это Union. Если вам для кратеров нужно Вычитание (Subtract), 
    # скорее всего в вашем движке это op: 1 или op: 2. Замените op_type ниже.
    op_type = 0 
    
    current_level_uuids = sphere_uuids
    while len(current_level_uuids) > 1:
        next_level_uuids = []
        # Берем узлы парами
        for i in range(0, len(current_level_uuids), 2):
            if i + 1 < len(current_level_uuids):
                # Объединяем два узла
                op_obj, uid = create_operator(
                    op_type, 
                    current_level_uuids[i], 
                    current_level_uuids[i+1]
                )
                entities.append(op_obj)
                next_level_uuids.append(uid)
            else:
                # Если остался один узел без пары, переносим его на следующий уровень
                next_level_uuids.append(current_level_uuids[i])
        current_level_uuids = next_level_uuids

    root_uuid = current_level_uuids[0]
    
    # 3. Создаем финальный слой и привязываем к нему корень дерева
    print("Создание корневого слоя...")
    layer_obj = create_layer(root_uuid)
    # Слой удобнее добавить в начало массива, хотя из-за ссылок UUID порядок не важен
    entities.insert(0, layer_obj)
    
    # 4. Формируем финальный JSON сцены
    scene_data = {
        "format": "dx12engine.scene",
        "name": "CraterLandscape",
        "version": 1,
        "voxelWorld": {
            "gridX": 128,
            "gridY": 20,
            "gridZ": 128,
            "lod0MaxDistance": 256.0,
            "lod1MaxDistance": 512.0,
            "meshCacheBudgetMB": 1024,
            "renderMode": 1,
            "streamingEnabled": True,
            "streamingEvictMargin": 128.0,
            "streamingRadius": 512.0,
            "worldMax": [1000.0, 250.0, 1000.0],
            "worldMin": [-1000.0, -50.0, -1000.0]
        },
        "entities": entities
    }
    
    # 5. Сохраняем в файл
    filename = "CraterLandscape.scene"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(scene_data, f, indent=2)
        
    print(f"Готово! Сцена {filename} сохранена. Всего узлов в графе: {len(entities)}")

if __name__ == "__main__":
    main()