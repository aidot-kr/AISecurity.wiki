* 과제명: 시계열 이상탐지(OOO 불량 검측), 2020.08
# 1. DataSet: 
  - Labview 계측(0.0000625초 가속도 x/y/z축), 1회 96만개 데이터 생성, 1달 30~70GB
  - 3회 측정 후 불량은 별도 검사
  - NG샘플 활용(고장을 낸 제품의 측정데이터)
# 2. 기존시도
  - 텐서플로 활용 CNN 기반 이미지(푸리에변환 그래프, 스펙토그램) 학습 모델 → 74~80%정확도, NG 샘플 판별 불가
  - 사이킷런 활용 K-최근접 이웃, 선형SVM, 의사결정나무, 랜덤포레스트, 인공신경망, 에이다부스트, 나이브베이즈 분류기 적용 
     → 63~71% 정확도, NG샘플 판별 가능
# 문제점1) Imbalanced Data 및 다수의 노이즈 포함된 시계열 
 ## 개선방법1. 전처리를 통한 데이터 정제
 1) Data Scaling – Robust Scaler, Standard Scaler  활용 (Robust:  Median과 IQR 사용으로 이상치에 둔감함, Standard: 표준정규분포 사용)
   % 사이키런의 스케일링 자료: https://mkjjo.github.io/python/2019/01/10/scaler.html
 2) Sub Sampling/상관성확인 – Fraud Detection Data와는 달리 Scaling  및 Sub Sampling 하여도 Class와의 상관성이 크게 달라지진 않았음 (현재 Spec 기준 분류와 Feature들이 고루 분포하고 있을 가능성이 있음) 
 3) 차원축소 Visualization – t-SNE, PCA, truncated SVD(특이값 분해) --> 정상/이상 데이터의 정제가 필요
t-SNE는 perplexity를 변경하면서 시각화되는 성능을 비교할 수 있고, PCA 및  SVD는 결국 가장 잘 구분할 수 있는 고유값 2가지를 선정하므로 그 결과가 같음을 볼 수 있다.
시각화를 통해 현재 Spec 기준의 분류방식으로 생성된 Label과 기존에 활용한 Feature들을 유지하면 모델 성능이 개선되지 않거나 특정 상황에 Overfitting 되는 경우가 생길 수 있음 

## 개선방법2. 양질의 데이터 확보를 위한 Noise 제거
 1) 대표성을 갖는 주요 데이터 샘플링(계층적 샘플링)
  → 현재 Feature기준 Euclidian/Cosine 거리 활용한 NG Sample 유사/반대 데이터 Sampling
 2) 대상선정의 적정성은 실험계획법으로 실제 실험(가능하다면) 또는 도메인전문가의 추정으로 24개 피처 선택 및 라벨링
  → PCA 등의 차원축소기법 또는 Clustering 기법 활용한 주요 피처 선택 및 라벨링 – 도메인 전문가와 Cross Validation
 3) 최소 수분의 라벨링 후 imbalanced Data 문제 해결을 위한 알고리즘적 접근시도
    - Singh, Naman D., and Abhinav Dhall. "Clustering and learning from imbalanced data." arXiv preprint arXiv:1811.00972 (2018).
    - 불균형 데이터에 대한 다양한 Oversampling 기법 및 kNN 클러스터링 기반 Oversampling 비교하여 kNN 클러스터링 기반 Oversampling이 불균형문제에서 효과적임을 나타냄
    - Krawczyk, Bartosz. "Learning from imbalanced data: open challenges and future directions." Progress in Artificial Intelligence 5.4 (2016): 221-232.
    - 불균형 데이터 학습에대한 연구내용 및 해결과제에 대한 정리 문서
     https://datascienceschool.net/view-notebook/c1a8dad913f74811ae8eef5d3bedc0c3/
     : 사이킷런에서 제공하는 비대칭 데이터 처리를 위한 다양한 기법 및 특징에 대한 정리

## 개선방법3. Imbalanced Data 이상탐지 연구 추가
 1) SMOTE(Synthetic Minority Over-sampling Technique)
  → Kaggle 자료 및 국내외 인터넷 참고 자료

 2) SMT-ENN, ADASYN, Cluster Based Oversampling 등 Oversampling 기반 알고리즘 성능 및 코드 자료 확보
  → 논문: Clustering and Learning from Imbalanced Data  https://arxiv.org/pdf/1811.00972.pdf
   → 코드(웹자료): https://datascienceschool.net/view-notebook/c1a8dad913f74811ae8eef5d3bedc0c3/

 3) 불균형 데이터 연구 동향
   -Krawczyk, Bartosz. "Learning from imbalanced data: open challenges and future directions." Progress in Artificial Intelligence 5.4 (2016): 221-232.
   - 표준 머신 러닝 알고리즘은 보통 데이터 Class 간의 개체수가 대략적으로 비슷하다고 가정하나 실제 문제에서는 데이터를 대표하는 일부 클래스 존재함
   -  특정 상황에서 방법론의 효과성보다는 아직 미해결된 불균형 데이터 관련 7가지 영역에 대해 소개
   - 7가지 주요 영역: ①이진분류, ②멀티클래스 불균형, ③다중 레이블(하나의 개체가 다수의 레이블을 가짐)/다중 인스턴스(하나의 레이블로 작업하지만 다수의 레이블을 내포함) ④불균형 시나리오에서의 회귀⑤불균형 데이터의 반지도/비지도 학습⑥불균형성을 지닌 데이터 수집 체계에서의 학습⑦불균형 빅데이터

 4) 이진 불균형 분류 – 양품/불량, 정상/비정상, 양성/음성 등 클래스 관계는 잘 정의되어 있으나 두 집단간 심한 불균형
   - 데이터 비율만으로 모델의 성능이 좌우되진 않음 (클래스의 표현과 분포가 잘 정의된 경우 성능이 우수하게 나오기도 함) 
   - Napierala와Stefanowski는 소수 데이터를 (Safe, Borderline: Rare, Outlier)로 구분하여 할당하는 것이 분류기 성능을 올리는 것에 유용하며 특히, Borderline 데이터세트인 경우 RBF커널 및 SVM 분류기가 잘 작동함 (아래는 소수 데이터셋의 예시)
   *Borderline: 겹치는 영역 중 Decision Boundary 근처로 소수 데이터가 존재,
   *Rare: 다수에 포함된 영역 안에서 고립된 2~3개의 클래스를 형성함
   *Outlier: 학습에서 제외시켜야하는 이상치

  - 소수 데이터 특성을 고려하지 않고 우선 Oversampling하여 아이디어를 얻고, 중요한 소수 데이터를 고려한 샘플링 설계
  - 데이터셋 내 노이즈와 이상치를 구분하기위한 연구 필요
  - 소수 개체 유형 식별은 k-최근접 이웃(k=5) 또는 커널기법(변환)이 주로 사용되지만 데이터의 Uniform 분포를 가정하고 있음에 주의
  - 사기 탐지나 화학정보학 분야는 0.1~0.02%까지의 극단적인 불균형 문제를 고려하는데 단순 무작위 추출이나 소수 데이터의 보완 없는 SMOTE 전처리는 분류성능 저하를 야기시킬 수 있음
  - 소수 클래스를 강화하고, 잠재 클래스에 대한 예측/구조화를 통한 접근이 필요
  - 랜덤포레스트 등 앙상블 학습 기법이 불균형 데이터를 다루는 가장 보편적인 접근이지만 데이터의 불균형성의 원인과 모델의 성능이 좋아지는 현상에 대한 디테일한 이해가 필요함. 특히, 투표(voting) 기반의 앙상블 테크닉은 불균형 데이터를 랜덤처리 한 경우 Base 분류기는 소수의 사례로 분류되는 것이 더 적도록 학습되는 것이 합리적이기 때문에 적절성에 대해 잘 고려해봐야 함

  5) 불균형 데이터의 반지도/비지도 학습 – 반지도학습(semi-supervised) 클러스터링에서 주로 나타나는데 데이터 그룹의 기본적인 클러스터 크기가 다르면 클러스터링 성능이 떨어짐(알고리즘 내 중심점 기반 균일성 효과 때문)
   - 불균형 데이터의 반지고/비지도하습 방법 개발에는 실제 데이터 세트에서 왜곡된 분포를 잘 반영할 수 있는지 측정 가능한 새로운 지표/지수가 제안되어야 함
  - 밀도 중심의 이웃 탐색 또는 특정 클러스터 내부 유사도 측정등이 고려되고 있음
  - 소수 데이터셋에 대해서만 클러스터링 적용하는 방법

u  Haixiang, Guo, et al. "Learning from class-imbalanced data: Review of methods and applications." Expert Systems with Applications 73 (2017): 220-239.
 - 524회 인용
- 2006년부터 출간된 500개의 논문에 대해 불균형 학습에서 소수 클래스에 해당하는 이벤트를 감지하는 방식의 전처리, 분류알고리즘, 모델링, 평가 등 리뷰
- 전처리
  - 리샘플링(Resampling): Undersampling, Oversampling, Hybrid-Sampling 기법 존재, 동일한 비율을 만들기보다 적정 수준의 비율을 만드는 정도로 사용됨
   : 새로운 기법을 리샘플링에 사용할 때는 클러스터링 기반, 거리기반, 진화알고리즘 기반이 사용됨
    : 리샘플링에 관한 특별한 발견
      ①수백개의 소수 데이터셋이 있으면 Undesampling이 효율적이고 효과도 더 좋음
    ②12개 이하의 소수 데이터만 있으면 Oversamping 방법 중 SMOTE 가 제일 나음 
     ③데이터셋이 너무 크면 Undersampling 후에 SMOTE 이 대안으로 제시됨 
     ④ SMOTE가 Outlier  감지에 약간 더 우수함
 - 알고리즘, 모델링 등의 내용은 Sampling 단계 이후 리뷰하여 추가하겠음 

 6) Oversampling 성능 비교

u  Singh, Naman D., and Abhinav Dhall. "Clustering and learning from imbalanced data." arXiv preprint arXiv:1811.00972 (2018).
 - 3회 인용
- Data set 구성 -  1~4: MNIST 손글씨 데이터 셋 Pair (7,5), (9,8), (6,2), (1,4) /5: SPI 프로젝트라 불리는 정신학 데이터셋 / 6: 보험사기 데이터셋
- Precision: True 예측 중 True 비율 / Recall: 실제 True 중 모델이 예측한 True 비율 / Accuracy: 정답률 (True, False 모두 고려) / F-score: Precision과 Recall의 조화평균 / G-Mean: Precision과 Recall의 기하평균(Precision 과 Recall의 차이가 많이 날 때 사용)
- Clustering 기반성능이 대체로 좋음
Oversampling 기법 실습: Imbalanced(원본), SMOTE, CBOS, ADASYN 에 대해 Sampling에 따른 머신러닝기반 Classifier 성능 비교 
지표: NG Sample 구분, PASS  예측 정확도 (진행중)

## 개선방법4. 양질의 데이터 확보를 위한 EDA 진행(Pass/Fail)
 - 일부 임계치 재조정하여 Pass/Fail 기준 재확인
 - 전체 데이터셋 기준 통계적 분석 수행
 - 각 임계치에 대한 통계적 유의미성 확인
 - 각 임계치별 t-test 및 PASS/FAIL의 구분 가능한 특징이 있는지 확인
 - Upper/Under IQR 초과 이상치 제거 후 데이터 변화 및 통계 분석 수행
 - 데이터 분포 재확인
 - 임계치 분류현황 재확인
 - 임계치 조정, 학습을 위한 NG Label 180건 기준,  파생변수 근거 등에 대해 전문가와 미팅 

## 개선방법5. 양질의 데이터 확보를 위한 패턴 추출작업 (Window Size, 파형분석 방식 결정)
 1) 파형 분석을 통한 이상치 데이터 추가 확보 방안 검토 https://figureking.tistory.com/54
  - FFT(Fast Fourier Transform): 삼각함수(사인,코사인)의 주기를 이용해 반복되는 계산을 생략하는 방식
    유한 수의 주요 주파수 구성요소 분석이 유용
  - PSD(Power Spectral Density): 임의의 진동 신호 특화화에 사용
  - 시간데이터를 특정 frame으로 구간을 나누고 이에 대한  FFT 변환값 사용 (37ms 기준 겹치는 구간 없이 사용시 이상 신호 1건당 133개의 파형데이터 확보 가능 → 전체 불량 데이터에서 600개 이상)  
  - 추후 Window 함수 적용 검토 (Sample들의 시작과 끝을 0으로 수렴시켜 정규화 시킴)
 2) 다양한 변환 기법 적용 후, 특정 구간 내 패턴 유사도 사용
  - 진동 변환 기법 추가 확보 필요
  - FFT 및 PSD 적용 시 육안 구분 가능한 특이 패턴 일부 확보
  - 현재 데이터 대비 5~ 10배 데이터 추가 예상
  - 패턴 유사도 기법 예시 (https://cs.kangwon.ac.kr/~ysmoon/courses/2017_2/dm/P-09.pdf) Euclidean Distance, DTW
  - FFT 변환의 경우 패턴 구분을 위한 적정 길이는 FFT size 600기준 15가 적정
 3) 실 데이터 적용결과
  - 파형 분석을 통한 이상치 데이터 추가 확보 방안 검토
  - 이상치 및 대표 양품 데이터 파형 추출 및 Window 함수 적용하여 비교
  - 상관성 분석 방법론 검토
    식별 패턴 구간에 대해 유클리드 거리, DTW, 심전도 방식 적용 후 유사도 측정이 가장 잘 되는 방식 선정
  - 이상치 5개 (MES 포함 11개)에 대한 상관성 분석 보고서
 4) 파형 데이터 가공 및 계층적 Sampling을 위한 전처리 코드 작성 (진행중)
  - Framing 적정 구간 선정  
  - Input size(Framing 크기)가 FFT size보다 작으면 Warning 뜨며 해상력이 좋지 못함
  - Framing 처리된 데이터는 FFT 변환을 통해 거의 유사한 형태로 구분됨
  - 디지털 신호는 나이키스트 이론에 의해 그 현상의 최대 주파수의 2배 초과 되도록 샘플링을 하면 원 신호를 그대로 복원 가능하고 총 80000개의 데이터셋을 가지므로, 640개씩 구간 구분(75ms)
  - 다른 변환 알고리즘 확보 (진행중) -->힐버트 변환을 통한 Envelope 추출
 5) .파형 분석을 통한 패턴 도출
  1) time series k-means  https://tslearn.readthedocs.io/en/stable/auto_examples/clustering/plot_kmeans.html#sphx-glr-auto-examples-clustering-plot-kmeans-py
  2) LSTM  https://www.kaggle.com/amirrezaeian/time-series-data-analysis-using-lstm-tutorial
     Tutorial 진행 (데이터 입력 형식 및 적용방법 익히기) 완료
- Tensorflow 2.0 버전으로 업그레이드 되며 예제 코드 중 일부 수정 필요
- Feature: 유효전력, 무효전력,  전류 및 용도별 사용량 등 7개
- Tensorflow의 Sequential 모델 활용하여 가정 전력 사용 예측 수행
- 사전 데이터 탐색 과정을 통해 시간단위로 데이터 재정렬 
- Y: 1시간 뒤의 총 전력 사용량, 학습데이터 1년(8,760), 검증 데이터 3년
- 70개의 메모리셀을 가지며 입력속성 7개 출력 1개로 구성됨
- 모델 학습 그래프
 6)파형 데이터 정규화를 위한 방안 검토 - 노이즈 제거
   - AutoEncoder 이상치 제거 https://data-newbie.tistory.com/161
    i.         Tutorial(기본 사용법 익히기) 
     .펄프-제지 공장의 설비 정지 데이터로 5%의 정지 데이터를 예측하기 위해 정상 데이터를 활용한 오토인코더 학습 수행
     .코드 개발자에게 데이터셋 요청하여 기본 데이터 확보 (시점: 18,398,  Feature: 59개)
     .학습그래프 및 성능
     .68개의 과검과 14개의 미검 존재하며 정확도 측면에서는 높은 값을 나타낼 수 있으나, 현업에서 사용하기에 어려운 수준
   - Kaggle의 유사 전처리 참조 https://www.kaggle.com/c/ashrae-energy-prediction/notebooks

## 개선방법6. 동적패턴 기반의 시계열 클러스터링 --> 이상/정상 그룹으로 필터링 처리 목적
  - 목적: 파형 데이터 전처리, 패턴식별(정상/모호1, 모호2, 모호3 등/비정상)
  - 현재 참고 소스 https://tslearn.readthedocs.io/en/stable/auto_examples/clustering/plot_kmeans.html#sphx-glr-auto-examples-clustering-plot-kmeans-py
  - 현 도메인 적용시 고려사항
  1) 시계열 클러스터링 성능지표 추출 - 기존 K-means의 elbow method, dunn index, 실루엣 점수 등 사용가능성 체크
     베이스라인 성능확보 후 전처리 최적화 - TimeSeriesScalerMeanVariance, TimeSeriesResampler 활용

    - 시계열 클러스터링 성능 지표 추출 
       (https://wiki.smu.edu.sg/18191isss608g1/img_auth.php/f/fd/Time_Series_Clustering_A_Decade_Review.pdf)

>      가) 정성지표
>          i. 시계열 중심 파형 시각화 및 시각적 유사도 / 차이 비교
>      `나) 정량지표`
>          `현재 False Positive Rate 및 Elbow Method 사용하여 적정 k 판단 코드 Run 중 `
>            `(k 범위: 1~33, Elbow Method 및 False Positive Rate 기록)`
>          `i. False Positive Rate`
>           `- 클러스터 분류 중 NG 샘플과 같은 클러스터의 정상 파형 개수 / 전체 정상 파형 개수`
>          `ii. CSM(Cluster Similarity Measure): 유클리드 거리, Mokowiski거리(제곱근이 아닌 q제곱근 유클리드 거리), DTW점수 등 클러스터 중심에서 각종 거리 지표 활용한 유사도 측정`
> `→ 각종 거리 지표는 k-means에서 클러스터 최적화시에 metric이라는 항목으로 충분히 넓은 거리를 유지하고 있는지`
>          `iii. Elbow Method using Inertia`
>           `iv. FM(Fowlkes and Mallow index): 정밀도와 재현율의 기하평균으로 계산됨.G-measure, G-Mean이라고도 쓰이며 주로 많이 사용되는 F-score는 정밀도와 재현율의 조화평균임`
>            `v. Jaccard Index, Jaccard Distance: 집합론적인 측면에서 유사도와 차이를 측정할 수 있는 지수`
  2) 모델 최적화
    1번 성능지표 기준으로 TimeSeriesKMeans의 하이퍼파라미터 최적화
    1번의 성능지표 향상을 목적으로 모델간 성능비교(DBA, Soft-DTW)
  3) 클러스터링 결과 확인 
   - 불량데이터 비교(클러스터링 그룹별 불량 식별 가능성 확인) 
   - 현업과 함께 그래프 분석(Insight 제공 가능여부 확인)   

## 개선방법6. 실험결과 1차

1) 파형 데이터 전처리 수행 (불량과 정상의 특징을 가장 잘 나타내는 형태로 변환)

 A. 기존 FFT(주파수 특징) 변환과 더불어 PSD(주파수별 에너지량) 변환, PSD 후 데시벨 변환(변화량 증폭) 수행
 B. 현재까지는 FFT변환이 가장 분류가 잘 되고 있으나, PSD이후 dB변환(기존 시스템에서 감지 안되던 불량 특성 감지)에 잠재성이 있음 확인
 C. 결과 그림은 부록으로 메일 하단에 순서대로 첨부합니다.

2)지표 수립 및 하이퍼파라미터 최적화

  A. 정성적으로 시각화하여 클러스터링이 잘 되었는지 확인하는 방법이 있음
  B. 시계열 클러스터링의 정량적 성능 판단을 위해 두가지 지표를 사용
 >     i. Inertia: 각 데이터들에서 가장 가까운 클러스터 중심까지의 거리의 합 → 작을수록 클러스터링이 잘 되었다고 판단
 >        ① 패키지에서 제공하여 특별히 수식등 작성 필요 없음
 >        ② 적정 k를 구하기 위한 Elbow Method 지표로 사용
 >     ii. False Positive Rate: 이상파형과 함께 분류된 정상파형을 False Positive로 정의 → 작을수록 클러스터링이 잘 되었다고 판단
 >         ① 정답지가 존재하므로 가장 객관적인 지표가 될 수 있음
 >         ② 현업과 의사소통시 지금 시스템과 비교를 하기 쉬움
  C. K 개수 최적화
     i. Inertia 및 False Positive Rate 활용한 Elbow Method 그래프 비교
     ii. 300포인트를 갖는 시계열로 Inertia 값이 커 Y축을 Log변환하여 나타냄
     iii. 일반적인 성능은 k = 6부터 큰 차이는 없을것으로 보이나 False Positive를 최소화하기 위해서는 k =11도 고려할만 함

## 개선방법7. 베이스 모델 확보 후 개선 진행
  1. 양질의 학습데이터 확보(1차완료) --> k-means 클러스터링 활용
  2. 모델을 통한 이상탐지 
      Autoencoder 활용한 기본 모델 생성
      1) 모델 구축에 활용한 예제: 텐서플로 코어 튜토리얼 (https://www.tensorflow.org/tutorials/generative/autoencoder)
      2) 1번, 4번 클러스터 데이터만 활용 (정상데이터 166개, 모호데이터 22개, 이상데이터 3개)

> 실험결과
> -전체 검증 데이터셋에대해 87%의 정확도를 가지나 모든 불량을 탐지해냄
> -불량 데이터의 Loss 값: [0.05914162, 0.03019748, 0.03311176] 으로 Threshold 0.03으로 설정하면 기존의 정상 제품을 대부분 정상처리하면서 NG 데이터를 분류하는 Base Model로 활용 가능
> 추후 진행 내용
> 1) 학습 / 검증 데이터셋의 조합 바꿔가며 Autoencoder 학습/검증
> 2) 전체 데이터셋으로 검증
> 3) 불량 판단을 최대화하며 정상데이터를 최대한 보존할 수 있는 Threshold 탐색

## 개선방법8. 베이스 모델 개선
  1) 학습데이터 라벨링 후 검증 등(아래 외 다양한 데이터 검증 검토)
   - 방법: 크로스 테이블 체크: https://bcho.tistory.com/1203
  2) Testset을 통한 Autoencoder 검증
  3) Autoencoder 개선 리서치: 
   - LSTM Autoencode 적용검토: https://towardsdatascience.com/lstm-autoencoder-for-anomaly-detection-e1f4f2ee7ccf
    



