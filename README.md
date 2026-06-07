# 一、模块概要：使用树模型自动构建规则
## 1. 该模块共有2个功能，一是根据scikit-learn库中的8种树模型构建规则，二是根据构建好的规则，进行规则的筛选

### 2. 目前该模块支持的scikit-learn库中的8种树模型分别为：
~~~
tree.DecisionTreeClassifier, 
tree.DecisionTreeRegressor, 
ensemble.RandomForestClassifier,
ensemble.RandomForestRegressor,
ensemble.BaggingClassifier,
ensemble.BaggingRegressor,
ensemble.ExtraTreesClassifier,
ensemble.ExtraTreesRegressor
~~~

### 3. 功能
    3.1 根据scikit-learn库中的8种树模型构建规则
    3.2 提取规则，支持多y一同提取
    3.3 根据构建好的规则，进行规则的筛选
    3.4 提取好的规则，有新数据过来，可以使用提取出来的规则计算相关指标


# 二、使用教程
请查看tutorial_code.ipynb使用教程，里面有具体使用方式

# 三、依赖包
scikit-learn和pandas

