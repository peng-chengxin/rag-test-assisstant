import pytest

def divide(a, b):

    if b == 0:
        raise ValueError("除数不能为0")
    return a / b


def test_divide_by_zero():
    with pytest.raises(ValueError):
        divide(10, 0)





@pytest.fixture
def db_connection():

    print("\n连接数据库")  
    db_info = {"connected": True}
    
    yield db_info 
    print("断开数据库")  


def test_database_connection(db_connection):

    print("执行测试：验证数据库连接状态")
    assert db_connection["connected"] is True

def test_div_zhengshu():
    assert divide(4,2)==2
def test_div_xiaoshu():
    assert divide(3,2)==1.5



