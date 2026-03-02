import random

class CustomActionPlanningSimulator:
    """
    ALFWorld Advanced Competition 準拠シミュレータ (V4対応版)
    - オブジェクト番号付け (apple 1, cabinet 2等)
    - 開閉状態 (is_open) の導入
    - AVAILABLE ACTIONS の自動生成
    """
    def __init__(self):
        self.rooms = ["kitchen", "bedroom", "living_room", "bathroom"]
        self.receptacles_def = {
            "kitchen": ["countertop", "fridge", "cabinet", "sinkbasin"],
            "bedroom": ["bed", "desk", "drawer"],
            "living_room": ["sofa", "coffeetable", "bookshelf"],
            "bathroom": ["toilet", "bathtubbasin", "sinkbasin", "garbagecan", "handtowelholder", "cabinet"]
        }
        self.items_def = {
            "kitchen": ["apple", "bread", "knife", "cup", "plate"],
            "bedroom": ["book", "laptop", "pillow", "pen"],
            "living_room": ["remote", "magazine", "cushion"],
            "bathroom": ["soapbottle", "towel", "toothbrush", "soapbar", "cloth"]
        }
        
        self.current_room = None
        self.environment_state = {} # receptacle -> {"items": [], "is_open": bool, "is_closable": bool}
        self.inventory = []
        self.goal_item = None
        self.goal_receptacle = None
        self.is_done = False
        self.history = []

    def reset(self):
        self.current_room = random.choice(self.rooms)
        self.inventory = []
        self.is_done = False
        
        # レセプタクルの初期化 (番号付き)
        self.environment_state = {}
        room_recs = self.receptacles_def[self.current_room]
        for idx, rec_name in enumerate(room_recs, 1):
            full_name = f"{rec_name} {idx}"
            is_closable = rec_name in ["fridge", "cabinet", "drawer"]
            self.environment_state[full_name] = {
                "items": [],
                "is_open": not is_closable, # 閉められないものは常に開いている
                "is_closable": is_closable
            }
        
        # アイテムの配置 (番号付き)
        available_items = self.items_def[self.current_room]
        active_items = []
        all_full_names = list(self.environment_state.keys())
        
        for idx, item_name in enumerate(available_items, 1):
            full_item_name = f"{item_name} {idx}"
            active_items.append(full_item_name)
            target_rec = random.choice(all_full_names)
            self.environment_state[target_rec]["items"].append(full_item_name)
            
        # 目標設定
        self.goal_item = random.choice(active_items)
        # 目標場所は現在の場所とは別、かつキャビネットやシンクなど
        self.goal_receptacle = random.choice([r for r in all_full_names if self.goal_item not in self.environment_state[r]["items"]])
        
        obs = f"You are in the middle of a {self.current_room}. Your task is to: put a {self.goal_item.split(' ')[0]} on {self.goal_receptacle}."
        actions = self._get_available_actions()
        
        full_obs = f"Here is your task. {obs}\nAVAILABLE ACTIONS:\n" + "\n".join(actions)
        return full_obs

    def _get_available_actions(self):
        actions = ["look", "inventory"]
        for rec in self.environment_state.keys():
            actions.append(f"go to {rec}")
            state = self.environment_state[rec]
            if state["is_closable"]:
                if state["is_open"]:
                    actions.append(f"close {rec}")
                else:
                    actions.append(f"open {rec}")
            
            if state["is_open"]:
                for item in state["items"]:
                    actions.append(f"take {item} from {rec}")
        
        for item in self.inventory:
            for rec in self.environment_state.keys():
                if self.environment_state[rec]["is_open"]:
                    actions.append(f"put {item} on {rec}")
        return sorted(list(set(actions)))

    def step(self, action: str):
        action = action.strip().lower()
        obs = "Nothing happened."
        
        try:
            if action.startswith("go to "):
                target = action.replace("go to ", "").strip()
                if target in self.environment_state:
                    state = self.environment_state[target]
                    if state["is_closable"] and not state["is_open"]:
                        obs = f"The {target} is closed."
                    else:
                        items = state["items"]
                        if items:
                            obs = f"On the {target}, you see a {', a '.join(items)}."
                        else:
                            obs = f"The {target} is empty."
                else:
                    obs = f"There is no {target} here."

            elif action.startswith("open "):
                target = action.replace("open ", "").strip()
                if target in self.environment_state:
                    if self.environment_state[target]["is_closable"]:
                        self.environment_state[target]["is_open"] = True
                        items = self.environment_state[target]["items"]
                        obs = f"You open the {target}. The {target} is open. In it, you see a {', a '.join(items)}." if items else f"You open the {target}. It is empty."
                    else:
                        obs = f"The {target} is already open."
                else:
                    obs = f"There is no {target} here."

            elif action.startswith("take "):
                # take [item] from [rec]
                parts = action.replace("take ", "").split(" from ")
                if len(parts) == 2:
                    item, rec = parts[0].strip(), parts[1].strip()
                    if rec in self.environment_state and item in self.environment_state[rec]["items"]:
                        self.environment_state[rec]["items"].remove(item)
                        self.inventory.append(item)
                        obs = f"You pick up the {item} from the {rec}."
                    else:
                        obs = f"You cannot take {item} from {rec}."

            elif action.startswith("put "):
                # put [item] on [rec] (or 'in')
                p = action.replace("put ", "")
                rec = None
                item = None
                for sep in [" on ", " in "]:
                    if sep in p:
                        item, rec = p.split(sep)
                        break
                
                if item and rec:
                    item, rec = item.strip(), rec.strip()
                    if item in self.inventory and rec in self.environment_state and self.environment_state[rec]["is_open"]:
                        self.inventory.remove(item)
                        self.environment_state[rec]["items"].append(item)
                        obs = f"You put the {item} on the {rec}."
                        if item == self.goal_item and rec == self.goal_receptacle:
                            obs += " Goal Completed!"
                            self.is_done = True
                    else:
                        obs = "Invalid action."

            elif action == "inventory":
                obs = f"You are carrying: {', '.join(self.inventory)}." if self.inventory else "You are not carrying anything."

            elif action == "look":
                obs = f"You are in the {self.current_room}."

        except Exception as e:
            obs = f"Error: {str(e)}"

        full_obs = f"{obs}\nAVAILABLE ACTIONS:\n" + "\n".join(self._get_available_actions())
        return full_obs, self.is_done
