#!/usr/bin/env python
# ! -*- coding: utf-8 -*-

'''
决策树：final
随机森林：final
多y同时规则提取：final
多条件筛选规则：final
'''

import pandas as pd
from sklearn import tree, ensemble
from sklearn.tree import _tree


class ExtractTreeRules:
    def __init__(self, model=None):

        if model is None:
            self.model = ensemble.RandomForestClassifier(max_depth=4, n_estimators=100, random_state=1024)
        else:
            self.model = model

        self.rule_lis = list()
        self.rules = dict()

    def _fit_single_y(self, tree_model, feature_names):

        # 进行规则提取
        if self.rule_lis:
            print('有规则！！！清空')
            self.rule_lis = list()

        if isinstance(tree_model, (tree.DecisionTreeClassifier, tree.DecisionTreeRegressor)):
            self._fit(tree_model, feature_names)
        elif isinstance(tree_model, (ensemble.RandomForestClassifier,
                                     ensemble.RandomForestRegressor,
                                     ensemble.BaggingClassifier,
                                     ensemble.BaggingRegressor,
                                     ensemble.ExtraTreesClassifier,
                                     ensemble.ExtraTreesRegressor)):
            for single_tree in tree_model.estimators_:
                self._fit(single_tree, feature_names)
        else:
            raise TypeError("""不支持该模型！！！只支持sklearn中的: 
                                            tree.DecisionTreeClassifier, 
                                            tree.DecisionTreeRegressor, 
                                            ensemble.RandomForestClassifier,
                                            ensemble.RandomForestRegressor,
                                            ensemble.BaggingClassifier,
                                            ensemble.BaggingRegressor,
                                            ensemble.ExtraTreesClassifier,
                                            ensemble.ExtraTreesRegressor""")

    def fit(self, X, y, feature_names=None):

        if not isinstance(y, list):
            raise KeyError("target参数需要是list类型，如：['target']")

        for i in y:
            if i not in X:
                raise KeyError('样本中没有目标变量{}！！！请检查！'.format(i))

        if feature_names is None:
            raise KeyError('请指定特征变量！！！'.format(i))

        # 进行规则提取
        if self.rules:
            print('有规则！！！清空')
            self.rules = dict()

        for y_ in y:
            self.model.fit(X[feature_names], X[y_])
            self._fit_single_y(self.model, feature_names)
            self.rules[y_] = self.rule_lis

    def _fit(self, tree_model, feature_names=None):

        tree_ = tree_model.tree_

        if feature_names:
            feature_name = [feature_names[i] if i != _tree.TREE_UNDEFINED
                            else None for i in tree_.feature]
        else:
            feature_name = ["feature_{}".format(i) for i in tree_.feature]

        def parse_tree_rule(node, path):

            if tree_.feature[node] != _tree.TREE_UNDEFINED:  ##tree_.feature[node]:::第node个节点的分割变量名

                name = feature_name[node]
                threshold = tree_.threshold[node]  ##tree_.threshold[node]第node个节点的分割阀值
                # print("第{}个节点左边叶子节点的node编号：".format(node), tree_.children_left[node])
                # print("第{}个节点右边叶子节点的node编号：".format(node), tree_.children_right[node])

                tmp_path = path + ['{} <= {}'.format(name, round(threshold, 4))]    #[f"(X.{name} <= {np.round(threshold, 4)})"]
                parse_tree_rule(tree_.children_left[node],
                                tmp_path)  ##tree_.children_left[node]:::第node个节点左边叶子节点的node编号

                tmp_path = path + ['{} > {}'.format(name, round(threshold, 4))]    #[f"(X.{name} > {np.round(threshold, 4)})"]
                parse_tree_rule(tree_.children_right[node],
                                tmp_path)  ##tree_.children_right[node] 第node个节点右边叶子节点的node编号
            else:
                rule = ' and '.join(path)    ###rule = ' & '.join(path)
                self.rule_lis.append(rule)
                # tt = path + [(tree_.value[node], tree_.n_node_samples[node])]
                # print(tt)

        # 初始
        node = 0
        path = []
        parse_tree_rule(node, path)

        return self

    def transform_old(self, X, target='target'):

        total = X[target].count()
        bad_count = X[target].sum()

        rules_list = []
        for i in self.rules:
            # rule_bin = X[eval(i)][target]    ###X[(X.GRZHZT <= 1.5) & (X.DWSSHY <= 14.5)].shape；i =     (X.GRZHZT <= 1.5) & (X.DWSSHY <= 14.5)
            rule_bin = X.query(i)[target]  ###i =     GRZHZT <= 1.5 & DWSSHY <= 14.5        ###rule_bin = X[eval(i)][target]
            bin_total = rule_bin.count()
            bad = rule_bin.sum()
            good = bin_total - bad
            cum_bad_rate = bad / bad_count
            cum_pass_rate = bin_total / total
            rules_list.append(
                [i, good, bad, bin_total, bad / bin_total, cum_bad_rate, cum_pass_rate, cum_bad_rate / cum_pass_rate])

        return pd.DataFrame(rules_list,
                            columns=['rule', 'good', 'bad', 'bin_total', 'bad_rate', 'cum_bad_rate', 'cum_pass_rate',
                                     'lift'])

    def transform(self, X, y=['target']):
        if not isinstance(y, list):
            raise KeyError("target参数需要是list类型，如：['target']")

        for i in y:
            if i not in X:
                raise KeyError('样本中没有目标变量{}！！！请检查！'.format(i))

        res_df = pd.DataFrame()
        for y_ in y:
            res_df_single = self._transform_single_y(X, y_)
            # res_df = res_df.append(res_df_single)
            if res_df.empty:
                res_df = res_df_single
            else:
                res_df = res_df.merge(res_df_single, on=['rule'], how='outer')

        return res_df

    def _transform_single_y(self, X, y='target'):

        total = X[y].count()
        pos_count = X[y].sum()
        total_pos_rate = pos_count/total

        rules_list = []
        for i in self.rules[y]:
            # rule_bin = X[eval(i)][target]    ###X[(X.GRZHZT <= 1.5) & (X.DWSSHY <= 14.5)].shape；i =     (X.GRZHZT <= 1.5) & (X.DWSSHY <= 14.5)
            rule_bin = X.query(i)[y]  ###i =     GRZHZT <= 1.5 & DWSSHY <= 14.5        ###rule_bin = X[eval(i)][target]
            bin_num = rule_bin.count()
            pos_num = rule_bin.sum()
            neg_num = bin_num - pos_num
            #cum_bad_rate = pos_num / pos_count
            bad_prop = pos_num / pos_count
            #cum_pass_rate = bin_num / total
            bin_prop = bin_num / total
            rules_list.append(
                [i, neg_num, pos_num, bin_num, pos_num / bin_num, bad_prop, bin_prop,(pos_num / bin_num) / total_pos_rate, bad_prop / bin_prop]) ####(cum_bad_rate / cum_pass_rate)为累计lift

        res_df = pd.DataFrame(rules_list,
                              columns=['rule', 'neg_cnt', 'pos_cnt', 'bin_cnt', 'pos_rate', 'pos_prop', 'bin_prop',
                                       'lift','累计lift'])
        res_df.columns = ['{}_{}'.format(y, i) if i != 'rule' else i for i in res_df.columns]

        return res_df

    def filter_rule(self, res, y=['label', 'label2', 'label3'], filter_methods={'lift': '1', 'bin_prop': '0.1'},
                    filter_methods_relation='and', y_filter_relation='or'):
        """
        过滤规则
        Args:
            res: 规则统计好的指标结果集
            y: y标签，list结构
            filter_methods: 过滤规则的指标指定，字典形式；{指标名称:指标阀值}。lift、cum_reject_rate、cum_pos_rate、pos_rate
            filter_methods_relation: 过滤规则时，指标之间的关系，是and关系，还是or关系
            y_filter_relation: 过滤规则时，y之间的关系，是and关系，还是or关系，一般是or

        Returns: 过滤后的规则集

        """
        multi_y_condition = list()
        for i in y:
            single_y_condition = list()
            for j in filter_methods:
                single_y_condition.append('{}_{} >= {}'.format(i, j, filter_methods[j]))
            # print(single_y_condition)
            # print('({})'.format(' {} '.format(filter_methods_relation).join(single_y_condition)))
            multi_y_condition.append('({})'.format(' {} '.format(filter_methods_relation).join(single_y_condition)))
        # print(multi_y_condition)
        multi_y_query = ' {} '.format(y_filter_relation).join(multi_y_condition)
        # print(multi_y_query)
        filter_res = res.query(multi_y_query)
        return filter_res


if __name__ == '__main__':
    pass
