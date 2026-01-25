import pickle

data = pickle.load(open("/home/pshinde31/Desktop/arm_teleop/rest_pose.pkl", "rb"))
print("Type:", type(data))
print("Top-level keys:", list(data.keys())[:20])
print(data["link_body_list"])

