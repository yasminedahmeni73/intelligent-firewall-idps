
class DecisionEngine:

    def decide(self, rf_prediction, if_prediction):

        if rf_prediction == 1:
            return "ATTACK"

        elif if_prediction == -1:
            return "SUSPECT"

        else:
            return "NORMAL"
